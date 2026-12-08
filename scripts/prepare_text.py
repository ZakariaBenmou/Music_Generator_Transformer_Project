"""Échantillon de texte pour le mélange de pré-entraînement (5 à 10 % de texte).

Lit FineWeb-Edu (sample-10BT) en streaming, tokenise avec le tokenizer Qwen
élargi et écrit, au même format que data/tokens (mais en uint32, car les
identifiants Qwen dépassent 65 535) :
    data/text/fineweb_edu/{train,val}/chunk_00000.bin / .idx
Chaque document se termine par <|endoftext|>.

Usage : venv/bin/python scripts/prepare_text.py --n-tokens 30000000
"""

import argparse
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def write(out_dir: Path, docs):
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.concatenate(docs).astype(np.uint32)
    lens = np.array([len(d) for d in docs], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    idx = np.stack([np.arange(len(docs)), offs, lens], 1).astype(np.int64)
    data.tofile(out_dir / "chunk_00000.bin")
    idx.tofile(out_dir / "chunk_00000.idx")
    print(f"{out_dir}: {len(docs)} documents, {len(data)} tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="models/qwen35-midi-init")
    ap.add_argument("--n-tokens", type=int, default=30_000_000)
    ap.add_argument("--n-val-docs", type=int, default=500)
    ap.add_argument("--min-score", type=float, default=3.0, help="score éducatif minimal")
    ap.add_argument("--out", default="data/text/fineweb_edu")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(ROOT / a.tokenizer)
    eos = tok.eos_token_id
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    val, train, n = [], [], 0
    batch = []

    def flush():
        nonlocal n
        enc = tok([x for x in batch], add_special_tokens=False)["input_ids"]
        for ids in enc:
            d = np.asarray(ids + [eos], dtype=np.uint32)
            if len(val) < a.n_val_docs:
                val.append(d)
            else:
                train.append(d)
                n += len(d)
        batch.clear()

    for ex in ds:
        if ex.get("score", 5) < a.min_score:
            continue
        batch.append(ex["text"])
        if len(batch) == 256:
            flush()
            print(f"\r{n / 1e6:.1f} M tokens", end="", flush=True)
            if n >= a.n_tokens:
                break
    if batch:
        flush()
    print()
    write(ROOT / a.out / "val", val)
    write(ROOT / a.out / "train", train)


if __name__ == "__main__":
    main()
