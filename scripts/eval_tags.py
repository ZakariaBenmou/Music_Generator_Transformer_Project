"""Le modèle respecte-t-il les tags demandés ? (étape texte → partition, version « tags »)

Pour N morceaux de validation (Aria + MuseScore), on prend leurs tags (data/tags/tags.tsv) comme
« demande », on génère un morceau depuis zéro, on recalcule ses tags techniques avec les mêmes
seuils (build_tags.py), puis on compare à la demande. Quatre conditions, mêmes graines :
  none       aucun tag (témoin : ce que le modèle fait spontanément) ;
  shuffled   les tags d'un AUTRE morceau, comparés à ceux du morceau d'origine (témoin) ;
  primary    tags principaux seulement (demande d'un utilisateur non musicien) ;
  all        tags principaux + avancés.
Le respect d'un tag est mesuré là où il est mesurable sur la musique : speed, dynamics,
polyphony, register, complexity (niveau exact, et à un niveau près), key, mode, style
(régularité rythmique ≥ 0,7 = partition). genre, media, region, period, form, length ne sont
pas mesurables automatiquement (length : la génération est coupée à --new-tokens).
L'écart entre « primary » / « all » et les témoins mesure ce que les tags apportent.

Guidage sans classifieur (--cfg γ > 1) : à chaque token, log p = log p(·|sans tags)
+ γ · (log p(·|tags) − log p(·|sans tags)) ; amplifie l'effet des tags, génération 2 fois plus lente.
Les conditions sans en-tête (none) ne changent pas : --reuse-from reprend celles d'une évaluation sans guidage.

Modèle Qwen (runs/tags/…) ou aria-medium + tags (runs/aria_tags/…, détecté par config.json["tag_tokens"]) :
mêmes morceaux, mêmes graines. Pour Aria, key et mode ne sont pas des tags du modèle (non demandés).

Usage : venv/bin/python scripts/eval_tags.py --model runs/tags/final --out outputs/eval_tags --n 100
        venv/bin/python scripts/eval_tags.py --model runs/aria_tags/final --out outputs/eval_tags_aria
        venv/bin/python scripts/eval_tags.py --cfg 2 --conditions primary,all \
            --reuse-from outputs/eval_tags --out outputs/eval_tags_cfg2
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_tags as bt  # noqa: E402
import extract_facts as ef  # noqa: E402
from data_mix import ADVANCED_TAGS, PRIMARY_TAGS  # noqa: E402
from generate import T, to_midi  # noqa: E402
from train import OnlyAllowed  # noqa: E402

MEASURED = ["speed", "dynamics", "polyphony", "register", "complexity", "key", "mode", "style"]
ORDINAL = {k: v for k, v in bt.LEVELS.items()}


def rank_grid():
    """Percentiles d'Aria (train) des grandeurs de la complexité, mis en cache."""
    p = ROOT / "data/tags/rank_grid.json"
    if p.exists():
        return {int(k): np.array(v) for k, v in json.loads(p.read_text()).items()}
    rows = list(csv.DictReader(open(ROOT / "data/splits/aria.tsv"), delimiter="\t"))
    facts = bt.load_facts("aria")
    A = np.array([bt.raw(facts[r["path"]]) for r in rows if r["split"] == "train" and r["path"] in facts])
    grid = {c: np.percentile(A[:, c], np.linspace(0, 100, 1001)) for c in (0, 3, 5, 6)}
    p.write_text(json.dumps({c: g.tolist() for c, g in grid.items()}))
    return grid


def measure(f, cuts, grid):
    """Tags techniques d'un morceau généré (mêmes règles que build_tags, tonalité sans filtre)."""
    v = bt.raw(f)
    t = {name: bt.level(v[i], cuts[name], bt.LEVELS[name])
         for name, i in (("speed", 0), ("dynamics", 1), ("polyphony", 3), ("register", 4))}
    cx = float(np.mean([np.interp(v[c], grid[c], np.linspace(0, 1, 1001)) for c in (0, 3, 5, 6)]))
    t["complexity"] = bt.level(cx, cuts["complexity"], bt.LEVELS["complexity"])
    k = f.get("tonalite_estimee")
    if k:
        t["key"], t["mode"] = bt.KEYS[k["tonique"]], ("major" if k["mode"] == "maj" else "minor")
    reg = f.get("regularite_rythmique")
    if reg is not None:
        t["style"] = "score" if reg >= 0.7 else "performance"
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/tags/final")
    ap.add_argument("--out", default="outputs/eval_tags")
    ap.add_argument("--n", type=int, default=100, help="morceaux demandés (≈ 3/4 Aria, 1/4 MuseScore)")
    ap.add_argument("--new-tokens", type=int, default=768)
    ap.add_argument("--conditions", default="none,shuffled,primary,all")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", type=float, default=1.0, help="échelle du guidage sans classifieur (1 = aucun)")
    ap.add_argument("--reuse-from", help="évaluation dont on recopie les conditions absentes de --conditions")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    cuts = json.loads((ROOT / "data/tags/thresholds.json").read_text())["seuils"]
    grid = rank_grid()

    # ---- demandes : morceaux de validation qui ont au moins 3 tags principaux
    rows = [r for r in csv.DictReader(open(ROOT / "data/tags/tags.tsv"), delimiter="\t") if r["split"] == "val"]
    rng = np.random.default_rng(a.seed)
    pick = []
    for src, k in (("aria", a.n - a.n // 4), ("musescore", a.n // 4)):
        cand = [r for r in rows if r["source"] == src and sum(bool(r[c]) for c in PRIMARY_TAGS) >= 3]
        pick += [cand[i] for i in rng.choice(len(cand), k, replace=False)]
    other = [pick[i] for i in np.roll(np.arange(len(pick)), len(pick) // 2)]  # tags d'un autre morceau

    mdir = ROOT / a.model
    arch = "aria" if "tag_tokens" in json.loads((mdir / "config.json").read_text()) else "qwen"
    if arch == "qwen":
        p_cols, a_cols = PRIMARY_TAGS, ADVANCED_TAGS
        tok = AutoTokenizer.from_pretrained(mdir)
        a2q = np.load(mdir / "abs_to_qwen.npy")
        q2a = {int(q): i for i, q in enumerate(a2q) if q >= 0}
        model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16, device_map="cuda").eval()
        allowed = list(q2a) + [tok.convert_tokens_to_ids("</midi>"), tok.eos_token_id]
        gen_kw = dict(do_sample=True, temperature=a.temperature, top_p=a.top_p, max_new_tokens=a.new_tokens,
                      use_cache=True, pad_token_id=tok.eos_token_id,
                      eos_token_id=[tok.convert_tokens_to_ids("</midi>"), tok.eos_token_id],
                      logits_processor=[OnlyAllowed(allowed, model.get_input_embeddings().weight.shape[0])])
        start = [tok.convert_tokens_to_ids("<midi>"), int(a2q[T.tok_to_id[("prefix", "instrument", "piano")]]),
                 int(a2q[T.tok_to_id["<S>"]])]

        def header(r, cols):
            return [tok.convert_tokens_to_ids(f"<c:{c}={r[c]}>") for c in cols if r[c]]

        def names(ids):
            return tok.convert_ids_to_tokens(ids)

        def gen_midi(prompt):
            kw = dict(gen_kw)
            if a.cfg != 1 and len(prompt) > len(start):  # l'inconditionnel = même début sans en-tête
                kw.update(guidance_scale=a.cfg, negative_prompt_ids=torch.tensor([start], device="cuda"))
            with torch.no_grad():
                g = model.generate(torch.tensor([prompt], device="cuda"), **kw)[0].cpu().numpy()
            return to_midi(g[len(prompt) - 2:], q2a)
    else:  # aria-medium + tags (aria_model.py)
        from add_tag_tokens_aria import tag_value
        from aria_model import AriaLM
        from train_aria import piano_generation_ids
        model = AriaLM.load(mdir).eval()
        tt = model.cfg["tag_tokens"]
        inv = {v: k for k, v in tt.items()}
        p_cols, a_cols = model.cfg["tag_primary"], model.cfg["tag_advanced"]
        allowed, eos, start = piano_generation_ids()

        def header(r, cols):
            return [tt[f"<c:{c}={tag_value(c, r[c])}>"] for c in cols if r[c]]

        def names(ids):
            return [inv[i] for i in ids]

        def gen_midi(prompt):
            ids = model.generate(prompt, a.new_tokens, allowed, {eos}, a.temperature, a.top_p,
                                 uncond_prompt=start if len(prompt) > len(start) else None, cfg_scale=a.cfg,
                                 time_id=T.tok_to_id["<T>"])
            seq = T.decode(start + ids)
            return T.detokenize(seq if seq[-1] == "<E>" else seq + ["<E>"])

    res_path = out / "results.jsonl"
    if a.reuse_from and not res_path.exists():  # témoins identiques avec ou sans guidage
        keep = set(a.conditions.split(","))
        with open(res_path, "w") as fw:
            for line in open(ROOT / a.reuse_from / "results.jsonl"):
                if json.loads(line)["cond"] not in keep:
                    fw.write(line)
    done = set()
    if res_path.exists():  # reprise
        done = {(j["i"], j["cond"]) for j in map(json.loads, open(res_path))}
    fo = open(res_path, "a")
    for i, r in enumerate(pick):
        for cond in a.conditions.split(","):
            if (i, cond) in done:
                continue
            src_tags = {"none": None, "shuffled": other[i], "primary": r, "all": r}[cond]
            cols = p_cols + (a_cols if cond in ("all", "shuffled") else [])
            prompt = (header(src_tags, cols) if src_tags else []) + start
            torch.manual_seed(a.seed * 100_000 + i)  # même graine pour les 4 conditions
            rec = {"i": i, "cond": cond, "cfg": a.cfg if a.cfg != 1 and len(prompt) > len(start) else 1.0,
                   "path": r["path"], "source": r["source"],
                   "demande": {c: r[c] for c in p_cols + a_cols if r[c]}, "cols_principaux": p_cols,
                   "prompt_tags": names(prompt[:-len(start)])}
            try:
                f_mid = out / f"{i:03d}_{cond}.mid"
                gen_midi(prompt).to_midi().save(f_mid)
                f = ef.facts_for(f_mid)
                rec["mesure"] = measure(f, cuts, grid) if "erreur" not in f else {}
                rec["notes"] = f.get("notes")
            except Exception as e:  # noqa: BLE001
                rec["erreur"] = f"{type(e).__name__}: {e}"[:200]
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
            print(i, cond, rec.get("mesure", rec.get("erreur")), flush=True)
    fo.close()
    summarize(res_path, out)


def summarize(res_path, out):
    """Taux de respect par tag et par condition, sur les morceaux où le tag est demandé ET mesurable.
    Toutes les conditions sont comparées à la demande d'origine (pour « shuffled », le modèle a
    reçu les tags d'un autre morceau : c'est le niveau du hasard informé)."""
    recs = [json.loads(l) for l in open(res_path)]
    conds = sorted({r["cond"] for r in recs}, key=["none", "shuffled", "primary", "all"].index)
    table = {}
    for tag in MEASURED:
        row = {}
        for c in conds:
            ok = near = n = 0
            for r in recs:
                want, got = r["demande"].get(tag), r.get("mesure", {}).get(tag)
                if r["cond"] != c or not want or not got:
                    continue
                if c == "primary" and tag not in r.get("cols_principaux", PRIMARY_TAGS):
                    continue  # pas demandé dans cette condition
                n += 1
                ok += want == got
                if tag in ORDINAL:
                    lv = ORDINAL[tag]
                    near += abs(lv.index(want) - lv.index(got)) <= 1
            if n:
                row[c] = {"exact": round(ok / n, 3), "n": n}
                if tag in ORDINAL:
                    row[c]["a_un_niveau"] = round(near / n, 3)
        table[tag] = row
    (out / "summary.json").write_text(json.dumps(table, indent=1, ensure_ascii=False))
    print("\nRespect des tags (exact ; à un niveau près pour les tags ordonnés) :")
    print(f"{'':12}" + "".join(f"{c:>20}" for c in conds))
    for tag, row in table.items():
        cells = []
        for c in conds:
            x = row.get(c)
            cells.append("—" if not x else f"{x['exact']:.2f}" + (f" ({x['a_un_niveau']:.2f})" if "a_un_niveau" in x else "")
                         + f" n={x['n']}")
        print(f"{tag:12}" + "".join(f"{s:>20}" for s in cells))
    nerr = sum("erreur" in r for r in recs)
    print(f"\n{len(recs)} générations, {nerr} invalides")


if __name__ == "__main__":
    main()
