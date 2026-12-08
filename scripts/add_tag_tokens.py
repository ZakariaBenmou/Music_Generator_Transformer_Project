"""Ajoute au modèle les tokens de tags qui n'existent pas encore (étape texte → partition).

Lit data/tags/tags.tsv, en déduit toutes les valeurs <c:colonne=valeur> utilisées, et ajoute
au tokenizer celles qui manquent. Les lignes d'embedding de réserve (le vocabulaire est
arrondi à un multiple de 128) suffisent : le modèle n'est pas agrandi. Ces lignes ont été
apprises comme « jamais prédites » ; elles sont réinitialisées à la moyenne des tokens <c:…>
existants plus un peu de bruit.

Usage : venv/bin/python scripts/add_tag_tokens.py --src runs/finetune_ms/best --out models/finetune-ms-tags-init
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from tokenizers import AddedToken
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TAG_COLS = ["genre", "period", "form", "difficulty", "media", "region", "speed", "dynamics", "length",
            "polyphony", "register", "complexity", "key", "mode", "style"]
# nom des colonnes de tags.tsv -> nom du champ dans le token (convention existante : period)
FIELD = {c: c for c in TAG_COLS}


def tag_token(col, val):
    return f"<c:{FIELD[col]}={val}>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/finetune_ms/best")
    ap.add_argument("--out", default="models/finetune-ms-tags-init")
    ap.add_argument("--tags", default="data/tags/tags.tsv")
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = ROOT / a.src, ROOT / a.out

    wanted = set()
    with open(ROOT / a.tags) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            for c in TAG_COLS:
                if r[c]:
                    wanted.add(tag_token(c, r[c]))
    tok = AutoTokenizer.from_pretrained(src)
    vocab = tok.get_vocab()
    new = sorted(t for t in wanted if t not in vocab)
    print(f"{len(wanted)} tokens de tags utilisés, {len(new)} nouveaux")

    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    emb = model.get_input_embeddings().weight
    n_before, rows = len(tok), emb.shape[0]
    assert n_before + len(new) <= rows, f"pas assez de lignes de réserve : {rows - n_before} < {len(new)}"
    tok.add_tokens([AddedToken(t, single_word=False, normalized=False) for t in new])
    ids = tok.convert_tokens_to_ids(new)
    assert ids == list(range(n_before, n_before + len(new))), "identifiants inattendus"

    cond_ids = [i for t, i in vocab.items() if t.startswith("<c:")]
    with torch.no_grad():
        old = emb[cond_ids]
        g = torch.Generator().manual_seed(a.seed)
        noise = torch.randn(len(new), emb.shape[1], generator=g) * old.std(0) * a.noise
        emb[n_before:n_before + len(new)] = old.mean(0) + noise
    assert model.lm_head.weight.data_ptr() == emb.data_ptr(), "embeddings non liés"

    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    shutil.copy(src / "abs_to_qwen.npy", out / "abs_to_qwen.npy")
    meta = json.loads((src / "midi_vocab.json").read_text())
    meta.update(tag_tokens=new, tag_first_id=n_before, tags_source=a.tags,
                tags_init=f"moyenne des <c:…> + bruit {a.noise} x std, graine {a.seed}", based_on=a.src)
    (out / "midi_vocab.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"Écrit {out} : tokens {n_before}–{n_before + len(new) - 1}, {rows} lignes d'embedding")


if __name__ == "__main__":
    main()
