"""Ajoute les tokens de tags au vocabulaire d'aria-medium-base (étape tags, version Aria).

Tags retenus (choix du 02/12, après eval_tags sur le modèle Qwen) :
  principaux : genre period form media region difficulty speed dynamics length style
  avancés    : polyphony register complexity
  retirés    : key, mode (étiquettes estimées, rares, aucun effet mesuré)
Chaque valeur présente dans data/tags/tags.tsv devient un token <c:colonne=valeur>, numéroté après
les 17 727 tokens d'Aria. Lignes d'embedding initialisées à la moyenne + bruit ; lignes de la tête de
sortie à la moyenne (ces tokens sont masqués en génération). La correspondance est écrite dans
config.json (tag_tokens, tag_primary, tag_advanced).

Usage : venv/bin/python scripts/add_tag_tokens_aria.py

Réinitialisation (essai du 03/12) : si --src a déjà des tokens de tags, mêmes identifiants, lignes refaites.
--norm-init : lignes de direction aléatoire, de norme égale à la norme moyenne des tokens d'Aria (au lieu de
moyenne + bruit, 10 fois trop petites : le premier affinage les a ignorées) ; --emb-scale s : stockées / s
(config["tag_emb_scale"], voir aria_model.py).
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from aria_model import AriaLM  # noqa: E402

TAG_PRIMARY = ["genre", "period", "form", "media", "region", "difficulty", "speed", "dynamics", "length", "style"]
TAG_ADVANCED = ["polyphony", "register", "complexity"]
ALIASES = {("form", "sonatine"): "sonatina", ("form", "valse"): "waltz", ("form", "variation"): "variations"}


def tag_value(col, val):
    """Valeur normalisée d'un tag (doublons de forme fusionnés)."""
    return ALIASES.get((col, val), val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models/aria-medium-base")
    ap.add_argument("--out", default="models/aria-medium-tags-init")
    ap.add_argument("--tags", default="data/tags/tags.tsv")
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--norm-init", action="store_true")
    ap.add_argument("--emb-scale", type=float, default=1.0)
    a = ap.parse_args()
    cols = TAG_PRIMARY + TAG_ADVANCED
    vals = {c: set() for c in cols}
    with open(ROOT / a.tags) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            for c in cols:
                if r[c]:
                    vals[c].add(tag_value(c, r[c]))
    names = [f"<c:{c}={v}>" for c in cols for v in sorted(vals[c])]

    m = AriaLM.load(ROOT / a.src, dtype=torch.float32, device="cpu")
    d = m.cfg["hidden_size"]
    old = m.cfg.get("tag_tokens")
    if old:  # réinitialisation : mêmes tokens
        assert sorted(old) == sorted(names), "tags différents de ceux du modèle source"
        n0 = min(old.values())
        tag_tokens = old
    else:
        n0 = m.cfg["vocab_size"]
        tag_tokens = {t: n0 + i for i, t in enumerate(names)}
    n1 = n0 + len(names)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        E, H = m.model.tok_embeddings.weight[:n0], m.lm_head.weight[:n0]
        if a.norm_init:
            r = torch.randn(len(names), d, generator=g)
            newE = r / r.norm(dim=-1, keepdim=True) * E.norm(dim=-1).mean()
        else:
            newE = E.mean(0) + torch.randn(len(names), d, generator=g) * E.std(0) * a.noise
        newE = newE / a.emb_scale
        newH = H.mean(0).expand(len(names), d)
        m.model.tok_embeddings = torch.nn.Embedding.from_pretrained(torch.cat([E, newE]), freeze=False)
        m.lm_head = torch.nn.Linear(d, n1, bias=False)
        m.lm_head.weight.copy_(torch.cat([H, newH]))
    m.cfg.update(vocab_size=n1, tag_tokens=tag_tokens, tag_primary=TAG_PRIMARY, tag_advanced=TAG_ADVANCED,
                 tag_emb_scale=a.emb_scale, based_on=a.src, licence_base="Apache-2.0 (loubb/aria-medium-base)")
    out = ROOT / a.out
    m.save(out)
    readme = ROOT / a.src / "README.md"
    shutil.copy(readme if readme.exists() else ROOT / "models/aria-medium-base/README.md",
                out / "README_aria-medium-base.md")
    print(f"{len(names)} tokens de tags ({n0}–{n1 - 1}) → {out}")
    for c in cols:
        print(f"  {c}: {sorted(vals[c])}")


if __name__ == "__main__":
    main()
