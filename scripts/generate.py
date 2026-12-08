"""Génère des continuations MIDI avec un modèle entraîné, et des statistiques simples.

Deux modes :
  --mode continue : prend le début de N morceaux de validation (Aria, MuseScore)
                    et le prolonge ; écrit prompt+suite et l'original pour comparer.
  --mode scratch  : part de <midi> seul (ou de tokens de conditionnement, --cond).

Pour chaque génération : MIDI valide ?, notes, tessiture, densité (notes/s),
polyphonie moyenne, durée médiane ; mêmes mesures sur la suite réelle.

Usage :
  venv/bin/python scripts/generate.py --model runs/essai_full/final --out outputs/gen_essai
  venv/bin/python scripts/generate.py --mode scratch --cond "<c:genre=jazz>" --n 4
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ariautils.tokenizer import AbsTokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from data_mix import build_sources  # noqa: E402
from train import OnlyAllowed  # noqa: E402

T = AbsTokenizer()


def to_midi(qwen_ids, q2a):
    """Identifiants Qwen (depuis <midi>) -> MidiDict, ou exception."""
    abs_ids = [q2a[int(t)] for t in qwen_ids if int(t) in q2a]
    seq = T.decode(abs_ids)
    if seq[-1] != "<E>":
        seq = seq + ["<E>"]
    return T.detokenize(seq)


def stats(md, t_from_ms=0):
    notes = [(md.tick_to_ms(n["data"]["start"]), md.tick_to_ms(n["data"]["end"]), n["data"]["pitch"])
             for n in md.note_msgs]
    notes = [n for n in notes if n[0] >= t_from_ms]
    if len(notes) < 2:
        return {"notes": len(notes)}
    s = np.array(notes, dtype=float)
    span = (s[:, 1].max() - s[:, 0].min()) / 1000
    grid = np.arange(s[:, 0].min(), s[:, 1].max(), 50)
    poly = np.mean([((s[:, 0] <= t) & (s[:, 1] > t)).sum() for t in grid[:4000]])
    return {"notes": len(notes), "duree_s": round(span, 1),
            "densite_notes_s": round(len(notes) / max(span, 1e-3), 2),
            "tessiture": [int(s[:, 2].min()), int(s[:, 2].max())],
            "hauteur_moy": round(float(s[:, 2].mean()), 1),
            "polyphonie": round(float(poly), 2),
            "duree_note_med_ms": int(np.median(s[:, 1] - s[:, 0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/essai_full/final")
    ap.add_argument("--out", default="outputs/gen_essai")
    ap.add_argument("--mode", choices=["continue", "scratch"], default="continue")
    ap.add_argument("--n", type=int, default=4, help="morceaux par source")
    ap.add_argument("--prompt-tokens", type=int, default=600, help="tokens MIDI du début gardés")
    ap.add_argument("--new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--cond", default="", help="tokens de conditionnement (mode scratch)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    mdir, out = ROOT / a.model, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(mdir)
    abs_to_qwen = np.load(mdir / "abs_to_qwen.npy")
    q2a = {int(q): i for i, q in enumerate(abs_to_qwen) if q >= 0}
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16, device_map="cuda").eval()
    allowed = list(q2a) + [tok.convert_tokens_to_ids("</midi>"), tok.eos_token_id]
    gen_kw = dict(do_sample=True, temperature=a.temperature, top_p=a.top_p,
                  max_new_tokens=a.new_tokens, use_cache=True, pad_token_id=tok.eos_token_id,
                  eos_token_id=[tok.convert_tokens_to_ids("</midi>"), tok.eos_token_id],
                  logits_processor=[OnlyAllowed(allowed, model.get_input_embeddings().weight.shape[0])])
    midi_open = tok.convert_tokens_to_ids("<midi>")

    jobs = []
    if a.mode == "continue":
        src = build_sources(mdir, tok, splits=("val",), cond_keep=1.0)
        for name in ("aria", "musescore"):
            s = src[f"{name}_val"]
            for k, i in enumerate(np.random.default_rng(a.seed).choice(len(s), a.n, replace=False)):
                d = s.get(int(i), np.random.default_rng(0))
                start = int(np.where(d == midi_open)[0][0]) + 1
                jobs.append((f"{name}_{k}", d[: start + a.prompt_tokens], d))
    else:
        cond = tok(a.cond, add_special_tokens=False)["input_ids"] if a.cond else []
        for k in range(a.n):
            jobs.append((f"scratch_{k}", np.array(cond + [midi_open, abs_to_qwen[T.tok_to_id[("prefix", "instrument", "piano")]],
                                                      abs_to_qwen[T.tok_to_id["<S>"]]]), None))

    report = []
    for name, prompt, full in jobs:
        with torch.no_grad():
            g = model.generate(torch.tensor(prompt, device="cuda").unsqueeze(0), **gen_kw)[0].cpu().numpy()
        start = int(np.where(g == midi_open)[0][0]) + 1
        rec = {"nom": name, "en_tete": tok.decode(prompt[: start - 1]), "tokens_generes": int(len(g) - len(prompt))}
        try:
            t_cut = -1  # mode scratch : le prompt n'a pas de notes (detokenize planterait)
            if full is not None:
                md_p = to_midi(prompt[start:], q2a)
                t_cut = max((md_p.tick_to_ms(n["data"]["start"]) for n in md_p.note_msgs), default=-1)
            md = to_midi(g[start:], q2a)
            md.to_midi().save(out / f"{name}_genere.mid")
            rec.update(valide=True, suite_generee=stats(md, t_cut + 1))
            if full is not None:
                md_r = to_midi(full[start:start + a.prompt_tokens + a.new_tokens], q2a)
                md_r.to_midi().save(out / f"{name}_original.mid")
                rec["suite_reelle"] = stats(md_r, t_cut + 1)
        except Exception as e:  # noqa: BLE001
            rec.update(valide=False, erreur=f"{type(e).__name__}: {e}"[:200])
        report.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("Écrit dans", out)


if __name__ == "__main__":
    main()
