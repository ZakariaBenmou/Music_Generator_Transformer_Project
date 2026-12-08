"""Compare notre modèle à loubb/aria-medium-base sur des cibles identiques.

Les deux modèles utilisent l'AbsTokenizer : on leur donne la même séquence
(<D> retiré, pas d'en-tête de conditionnement) et on mesure la perte (nats/token)
sur exactement les mêmes positions : les tokens de notes après <S>, dans les
--window premiers tokens de chaque morceau.

Pour notre modèle, deux mesures :
  - "complet" : softmax sur tout le vocabulaire Qwen (251 k) ;
  - "midi"    : softmax restreinte aux tokens MIDI (comparable à Aria, dont le
                vocabulaire ne contient que du MIDI).

Attention : aria-medium-base a été entraîné sur Aria-MIDI ; nos fichiers de
validation Aria sont probablement dans ses données d'entraînement (avantage
pour lui). MuseScore n'a été vu par aucun des deux modèles.

Usage : venv/bin/python scripts/compare_baseline.py --ours runs/essai_full/final
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ariautils.tokenizer import AbsTokenizer
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from tokenize_dataset import load_split  # noqa: E402

T = AbsTokenizer()


def category(abs_id):
    t = T.id_to_tok[abs_id]
    if isinstance(t, tuple):
        return {"piano": "note", "onset": "debut", "dur": "duree"}.get(t[0], "autre")
    return {"<T>": "temps", "<E>": "fin"}.get(t, "autre")


def docs_from(source, n, window, seed=0):
    chunks = load_split(source, "val")
    allidx = [(ci, int(o), int(l)) for ci, (_, idx) in enumerate(chunks) for _, o, l in idx]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(allidx), min(n, len(allidx)), replace=False)
    d_id = T.tok_to_id["<D>"]
    out = []
    for p in pick:
        ci, o, l = allidx[p]
        d = np.asarray(chunks[ci][0][o:o + l], dtype=np.int64)
        out.append(d[d != d_id][:window])
    return out


@torch.no_grad()
def nll_aria(model, seq):
    x = torch.tensor(seq, device="cuda").unsqueeze(0)
    out = model(input_ids=x, use_cache=False)  # son code de cache date de transformers 4.45
    logits = out.logits if hasattr(out, "logits") else out[0]
    lp = F.log_softmax(logits[0, :-1].float(), -1)
    return -lp.gather(1, x[0, 1:, None])[:, 0].cpu().numpy()  # nll[j] = cible seq[j+1]


@torch.no_grad()
def nll_ours(model, seq, abs_to_qwen, midi_open, midi_ids, chunk=512):
    q = np.concatenate([[midi_open], abs_to_qwen[seq]])
    x = torch.tensor(q, device="cuda").unsqueeze(0)
    h = model.model(input_ids=x).last_hidden_state[0]
    W = model.lm_head.weight
    full, midi = [], []
    tgt = x[0, 1:]
    midi_ids = torch.as_tensor(midi_ids, device="cuda")
    pos_in_midi = torch.full((W.shape[0],), -1, device="cuda", dtype=torch.long)
    pos_in_midi[midi_ids] = torch.arange(len(midi_ids), device="cuda")
    for s in range(0, len(q) - 1, chunk):
        lg = (h[s:min(s + chunk, len(q) - 1)] @ W.T).float()
        t = tgt[s:s + len(lg)]
        full.append(-F.log_softmax(lg, -1).gather(1, t[:, None])[:, 0])
        lm = lg[:, midi_ids]
        midi.append(-F.log_softmax(lm, -1).gather(1, pos_in_midi[t][:, None])[:, 0])
    # position j de q prédit q[j+1] = seq[j] : on décale pour aligner sur Aria (cible seq[j+1])
    return torch.cat(full).cpu().numpy()[1:], torch.cat(midi).cpu().numpy()[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="runs/essai_full/final")
    ap.add_argument("--aria", default="models/aria-medium-base")
    ap.add_argument("--n-aria", type=int, default=200)
    ap.add_argument("--n-musescore", type=int, default=100)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--out", default="outputs/compare_baseline.json")
    a = ap.parse_args()

    sets = {"aria": docs_from("aria", a.n_aria, a.window),
            "musescore": docs_from("musescore", a.n_musescore, a.window)}
    odir = ROOT / a.ours
    abs_to_qwen = np.load(odir / "abs_to_qwen.npy").astype(np.int64)
    midi_ids = sorted(int(x) for x in abs_to_qwen[abs_to_qwen >= 0])

    res = defaultdict(lambda: defaultdict(list))  # res[set][modele] = nll concaténés
    cats = {k: [] for k in sets}
    for k, docs in sets.items():
        for d in docs:
            cats[k].append(np.array([category(int(t)) for t in d[2:]]))

    # 1. Aria (code distant relu : modeling_aria.py, sans accès fichier/réseau)
    aria = AutoModelForCausalLM.from_pretrained(ROOT / a.aria, trust_remote_code=True,
                                                dtype=torch.bfloat16).cuda().eval()
    for k, docs in sets.items():
        for d in docs:
            res[k]["aria_medium"].append(nll_aria(aria, d)[1:])

    del aria
    torch.cuda.empty_cache()

    # 2. notre modèle
    ours = AutoModelForCausalLM.from_pretrained(odir, dtype=torch.bfloat16, device_map="cuda").eval()
    from transformers import AutoTokenizer
    midi_open = AutoTokenizer.from_pretrained(odir).convert_tokens_to_ids("<midi>")
    for k, docs in sets.items():
        for d in docs:
            f, m = nll_ours(ours, d, abs_to_qwen, midi_open, midi_ids)
            res[k]["nous_complet"].append(f[1:])  # cibles d[2:]
            res[k]["nous_midi"].append(m[1:])
    report = {}
    for k in sets:
        c = np.concatenate(cats[k])
        report[k] = {"documents": len(sets[k]), "cibles": int(len(c))}
        for m, v in res[k].items():
            v = np.concatenate(v)
            assert len(v) == len(c), (k, m, len(v), len(c))
            report[k][m] = {"moyenne": round(float(v.mean()), 4),
                            **{cat: round(float(v[c == cat].mean()), 4)
                               for cat in ("note", "debut", "duree", "temps") if (c == cat).any()}}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps({"args": vars(a), "resultats": report}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
