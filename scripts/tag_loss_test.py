"""Le modèle se sert-il de son en-tête ? Perte sur la même musique de validation sous plusieurs en-têtes.

1. Tags (modèle affiné, ex. runs/aria_tags2/final) : vrais tags (tous), aucun, tags d'un autre morceau.
2. Préfixes natifs d'Aria ((prefix, genre|form|composer, …), insérés avant (prefix, instrument, piano)
   comme le fait AbsTokenizer) sur les morceaux Aria dont les métadonnées les permettent :
   vrais préfixes, aucun, préfixes d'un autre morceau ; pour le modèle de base et le modèle affiné.
Perte = nats/token sur les tokens de musique (après <S>), tronqués à --music-tokens ; aussi sur les 256 premiers.
Si « vrais » ≈ « aucun » ≈ « autre », l'en-tête est ignoré.

Usage : venv/bin/python scripts/tag_loss_test.py [--model runs/aria_tags2/final] [--n 64]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from aria_model import AriaLM  # noqa: E402
from generate import T  # noqa: E402
from tokenize_dataset import load_split  # noqa: E402
from train_aria import load_tags_aria  # noqa: E402

PIANO = T.tok_to_id[("prefix", "instrument", "piano")]
S = T.tok_to_id["<S>"]


@torch.no_grad()
def losses(model, head, music):
    ids = torch.as_tensor([head + [PIANO, S] + music], device="cuda")
    lg = model(ids)[0].float()
    k = len(head) + 2  # premier token de musique
    nll = F.cross_entropy(lg[k - 1:-1], ids[0, k:], reduction="none")
    return nll.mean().item(), nll[:256].mean().item()


def music_of(chunks, off, ln, n):
    x = np.asarray(chunks[0][off:off + ln]).tolist()
    return [int(t) for t in x[x.index(S) + 1:][:n]]


def native_prefix(meta):
    """Préfixes natifs d'Aria pour une ligne de data/splits/aria.tsv (ordre d'AbsTokenizer : genre, form, composer)."""
    out = []
    for field, val in (("genre", meta["genre"]), ("form", meta["form"]), ("composer", meta["composer"])):
        v = (val or "").strip().lower()
        v = {"etude": "étude"}.get(v, v)
        if ("prefix", field, v) in T.tok_to_id:
            out.append(T.tok_to_id[("prefix", field, v)])
    return out


def run(model, cases, label):
    res = {}
    for cond in cases[0][1]:
        a = np.array([losses(model, heads[cond], mus) for mus, heads in cases])
        res[cond] = {"perte": round(float(a[:, 0].mean()), 4), "perte_256": round(float(a[:, 1].mean()), 4)}
    print(label, json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/aria_tags2/final")
    ap.add_argument("--base", default="models/aria-medium-base")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--music-tokens", type=int, default=2048)
    ap.add_argument("--out", default="outputs/tag_loss_test.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    model = AriaLM.load(ROOT / a.model).eval()
    cfg = model.cfg
    tags = load_tags_aria(ROOT / "data/tags/tags.tsv", cfg)
    report = {}

    # ---- 1. tags
    for src in ("musescore", "aria"):
        chunks = load_split(src, "val")
        docs = [(c, int(r), int(o), int(ln)) for c, (_, idx) in enumerate(chunks) for r, o, ln in idx
                if (tags[src][int(r)] >= 0).sum() >= 3 and ln > 600]
        docs = [docs[i] for i in rng.choice(len(docs), min(a.n, len(docs)), replace=False)]
        hd = [[int(t) for t in tags[src][r] if t >= 0] for _, r, _, _ in docs]
        cases = []
        for j, (c, r, o, ln) in enumerate(docs):
            mus = music_of(chunks[c], o, ln, a.music_tokens)
            cases.append((mus, {"vrais": hd[j], "aucun": [], "autre": hd[(j + 1) % len(docs)]}))
        report[f"tags_{src}"] = run(model, cases, f"tags, {src} ({len(cases)} morceaux)")

    # ---- 2. préfixes natifs (Aria seulement : métadonnées genre / form / composer)
    meta = list(csv.DictReader(open(ROOT / "data/splits/aria.tsv"), delimiter="\t"))
    chunks = load_split("aria", "val")
    docs = [(c, int(r), int(o), int(ln)) for c, (_, idx) in enumerate(chunks) for r, o, ln in idx
            if ln > 600 and len(native_prefix(meta[int(r)])) >= 2]
    docs = [docs[i] for i in rng.choice(len(docs), min(a.n, len(docs)), replace=False)]
    pf = [native_prefix(meta[r]) for _, r, _, _ in docs]
    cases = []
    for j, (c, r, o, ln) in enumerate(docs):
        mus = music_of(chunks[c], o, ln, a.music_tokens)
        # le préfixe éventuellement déjà présent dans les tokens stockés est retiré : music_of part de <S>
        autre = next(pf[(j + k) % len(docs)] for k in range(1, len(docs)) if pf[(j + k) % len(docs)] != pf[j])
        cases.append((mus, {"vrais": pf[j], "aucun": [], "autre": autre}))
    print("exemples de préfixes :", [T.decode(p) for p in pf[:4]])
    report["natifs_affine"] = run(model, cases, f"préfixes natifs, modèle affiné ({len(cases)} morceaux)")
    del model
    torch.cuda.empty_cache()
    base = AriaLM.load(ROOT / a.base).eval()
    report["natifs_base"] = run(base, cases, f"préfixes natifs, aria-medium-base ({len(cases)} morceaux)")
    (ROOT / a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
