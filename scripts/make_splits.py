"""Découpage entraînement / validation / test (étape 3 du plan).

Aria-MIDI : groupe = (compositeur, opus, numéro) quand compositeur et opus
sont connus, sinon file_id. Tous les segments d'un groupe vont du même côté.
MuseScore : groupe = titre normalisé (partie après " - "), pour que les
arrangements d'un même morceau restent ensemble.

L'affectation est déterministe (hash du groupe) : relancer le script donne
le même découpage.

Sorties : data/splits/aria.tsv, data/splits/musescore.tsv, data/splits/summary.json
"""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARIA_DIR = ROOT / "data/aria-midi/raw/aria-midi-v1-pruned-ext"
MS_DIR = ROOT / "musescore_midi_files"
OUT = ROOT / "data/splits"

META_FIELDS = ["genre", "composer", "music_period", "form", "difficulty",
               "performer", "opus", "piece_number", "key_signature"]

# Mots qui distinguent des arrangements, pas des morceaux.
MS_STOPWORDS = {
    "piano", "solo", "cover", "easy", "arrangement", "arranged", "arr", "version",
    "ver", "ost", "theme", "from", "the", "a", "an", "of", "for", "and", "by",
    "sheet", "music", "full", "short", "simple", "advanced", "intermediate",
    "beginner", "tutorial", "transcription", "original", "official", "op", "no",
}


def bucket(key: str) -> float:
    """Nombre déterministe dans [0, 1) dérivé de la clé de groupe."""
    h = hashlib.sha1(key.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def assign(key: str, val: float, test: float) -> str:
    b = bucket(key)
    if b < val:
        return "val"
    if b < val + test:
        return "test"
    return "train"


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"\(\d+\)$", "", s.strip())          # doublons « (1) »
    s = re.sub(r"[\W_]+", " ", s)                    # garde les lettres CJK
    return " ".join(w for w in s.split() if w not in MS_STOPWORDS)


def aria_group(fid: str, meta: dict) -> str:
    comp, opus = meta.get("composer"), meta.get("opus")
    if comp and opus is not None:
        return f"work:{comp}|{opus}|{meta.get('piece_number')}"
    return f"file:{fid}"


def split_aria(val: float, test: float):
    meta = json.loads((ARIA_DIR / "metadata.json").read_text())
    rows = []
    for p in sorted((ARIA_DIR / "data").glob("*/*.mid")):
        fid, seg = p.stem.rsplit("_", 1)
        m = meta[str(int(fid))]
        md = m["metadata"]
        g = aria_group(fid, md)
        rows.append({
            "path": str(p.relative_to(ROOT)),
            "file_id": fid,
            "segment": seg,
            "group": g,
            "split": assign("aria:" + g, val, test),
            "audio_score": m["audio_scores"].get(seg, ""),
            **{f: md.get(f, "") for f in META_FIELDS},
        })
    return rows


def split_musescore(val: float, test: float):
    rows = []
    for p in sorted(MS_DIR.glob("*.mid")):
        title = p.stem.split(" - ")[-1]
        key = norm_text(title) or norm_text(p.stem) or p.stem
        rows.append({
            "path": str(p.relative_to(ROOT)),
            "group": key,
            "split": assign("musescore:" + key, val, test),
        })
    return rows


def write_tsv(rows, path: Path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def check(rows, name):
    by_group = defaultdict(set)
    for r in rows:
        by_group[r["group"]].add(r["split"])
    leaks = sum(1 for s in by_group.values() if len(s) > 1)
    assert leaks == 0, f"{name}: {leaks} groupes à cheval sur plusieurs splits"
    if "file_id" in rows[0]:
        by_fid = defaultdict(set)
        for r in rows:
            by_fid[r["file_id"]].add(r["split"])
        assert all(len(s) == 1 for s in by_fid.values()), "file_id à cheval"
    c = Counter(r["split"] for r in rows)
    g = Counter()
    for s in by_group.values():
        g[next(iter(s))] += 1
    print(f"{name}: fichiers {dict(c)} | groupes {dict(g)}")
    return {"fichiers": dict(c), "groupes": dict(g)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aria-val", type=float, default=0.005)
    ap.add_argument("--aria-test", type=float, default=0.005)
    ap.add_argument("--ms-val", type=float, default=0.05)
    ap.add_argument("--ms-test", type=float, default=0.05)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    aria = split_aria(a.aria_val, a.aria_test)
    ms = split_musescore(a.ms_val, a.ms_test)
    summary = {
        "params": vars(a),
        "aria": check(aria, "Aria"),
        "musescore": check(ms, "MuseScore"),
        "aria_groupes_oeuvre": sum(1 for g in {r["group"] for r in aria}
                                   if g.startswith("work:")),
    }
    write_tsv(aria, OUT / "aria.tsv")
    write_tsv(ms, OUT / "musescore.tsv")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Écrit dans", OUT)


if __name__ == "__main__":
    main()
