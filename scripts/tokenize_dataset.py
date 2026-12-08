"""Tokenisation parallèle vers des morceaux memmap (étape 4 du plan).

Lit data/splits/<source>.tsv et écrit, pour chaque split :
    data/tokens/<source>/<split>/chunk_00000.bin   uint16, tokens concaténés
    data/tokens/<source>/<split>/chunk_00000.idx   int64 [n_docs, 3] = (ligne TSV, début, longueur)
plus data/tokens/vocab.json (id -> token AbsTokenizer) et un stats.json par split.

Les identifiants sont ceux de l'AbsTokenizer (vocabulaire de 17 727) ; le
décalage vers le vocabulaire Qwen se fera au chargement. Chaque document est
la séquence complète : préfixes, <S>, notes, <E>.

Reprise : un morceau déjà écrit est sauté (écriture .tmp puis renommage).
Les fichiers contenant un instrument autre que le piano sont écartés.

Usage :
    venv/bin/python scripts/tokenize_dataset.py --source aria [--limit 2000]
    venv/bin/python scripts/tokenize_dataset.py --source musescore
Lecture : voir load_split() en bas de fichier.
"""

import argparse
import csv
import json
import os
import random
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data/splits"
TOKENS = ROOT / "data/tokens"

TOK = None


def _init():
    global TOK
    from ariautils.tokenizer import AbsTokenizer
    TOK = AbsTokenizer()


def tokenize_one(path: str):
    """AbsTokenizer insère <D> à une position aléatoire près de la fin (et
    mélange les préfixes) : graine fixée par fichier pour être reproductible."""
    from ariautils.midi import MidiDict
    random.seed(zlib.crc32(path.encode("utf-8")))
    try:
        md = MidiDict.from_midi(ROOT / path)
        seq = TOK.tokenize(md)
    except Exception as e:  # noqa: BLE001
        return None, f"erreur:{type(e).__name__}"
    instr = {t[2] for t in seq if isinstance(t, tuple) and t[:2] == ("prefix", "instrument")}
    if instr - {"piano"}:
        return None, "non_piano"
    ids = TOK.encode(seq)
    if len(ids) < 16:
        return None, "trop_court"
    return np.asarray(ids, dtype=np.uint16), "ok"


def process_chunk(job):
    out_dir, chunk_id, items = job  # items = [(ligne, chemin)]
    out_dir = Path(out_dir)
    bin_path = out_dir / f"chunk_{chunk_id:05d}.bin"
    idx_path = out_dir / f"chunk_{chunk_id:05d}.idx"
    if bin_path.exists() and idx_path.exists():
        return chunk_id, None
    parts, index, status, pos = [], [], Counter(), 0
    for row, path in items:
        ids, st = tokenize_one(path)
        status[st] += 1
        if ids is None:
            continue
        parts.append(ids)
        index.append((row, pos, len(ids)))
        pos += len(ids)
    data = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    idx = np.asarray(index, dtype=np.int64).reshape(-1, 3)
    for arr, p in ((data, bin_path), (idx, idx_path)):
        tmp = p.with_suffix(p.suffix + ".tmp")
        with open(tmp, "wb") as f:
            arr.tofile(f)
        os.replace(tmp, p)
    (out_dir / f"chunk_{chunk_id:05d}.status.json").write_text(json.dumps(status))
    return chunk_id, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["aria", "musescore"], required=True)
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="test : N premières lignes par split")
    ap.add_argument("--out", type=Path, default=TOKENS)
    a = ap.parse_args()

    _init()
    a.out.mkdir(parents=True, exist_ok=True)
    vocab = {i: str(t) for t, i in TOK.tok_to_id.items()}
    (a.out / "vocab.json").write_text(json.dumps(
        {"name": "AbsTokenizer", "vocab_size": TOK.vocab_size,
         "pad_id": TOK.pad_id, "id_to_token": vocab}, ensure_ascii=False))

    with open(SPLITS / f"{a.source}.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    jobs = []
    for split in ("val", "test", "train"):
        items = [(i, r["path"]) for i, r in enumerate(rows) if r["split"] == split]
        if a.limit:
            items = items[: a.limit]
        d = a.out / a.source / split
        d.mkdir(parents=True, exist_ok=True)
        for c in range(0, len(items), a.chunk_size):
            jobs.append((str(d), c // a.chunk_size, items[c: c + a.chunk_size]))
    n_files = sum(len(j[2]) for j in jobs)
    print(f"{a.source}: {n_files} fichiers, {len(jobs)} morceaux, {a.workers} workers", flush=True)

    t0, done = time.time(), 0
    with Pool(a.workers, initializer=_init, maxtasksperchild=20) as pool:
        for k, (cid, st) in enumerate(pool.imap_unordered(process_chunk, jobs), 1):
            if st is not None:
                done += sum(st.values())
            el = time.time() - t0
            if k % 5 == 0 or k == len(jobs):
                rate = done / el if el else 0
                print(f"[{k}/{len(jobs)}] {done} fichiers traités, {rate:.0f} fichiers/s, "
                      f"{el / 60:.1f} min", flush=True)

    for split in ("val", "test", "train"):
        d = a.out / a.source / split
        st, n_tok, n_doc = Counter(), 0, 0
        for p in sorted(d.glob("chunk_*.status.json")):
            st.update(json.loads(p.read_text()))
        for p in sorted(d.glob("chunk_*.idx")):
            idx = np.fromfile(p, dtype=np.int64).reshape(-1, 3)
            n_doc += len(idx)
            n_tok += int(idx[:, 2].sum())
        stats = {"documents": n_doc, "tokens": n_tok, "statuts": dict(st)}
        (d / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        print(split, stats, flush=True)


def load_split(source: str, split: str, root: Path = TOKENS, dtype=np.uint16):
    """Renvoie [(memmap_tokens, index[n,3]), ...] pour un split."""
    d = Path(root) / source / split
    out = []
    for b in sorted(d.glob("chunk_*.bin")):
        if not b.with_suffix(".idx").exists():  # morceau en cours d'écriture
            continue
        idx = np.fromfile(b.with_suffix(".idx"), dtype=np.int64).reshape(-1, 3)
        if len(idx):
            out.append((np.memmap(b, dtype=dtype, mode="r"), idx))
    return out


if __name__ == "__main__":
    main()
