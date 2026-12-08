"""Test de l'AbsTokenizer d'Aria sur un échantillon (étape 2 du plan).

- aller-retour MIDI -> tokens -> MIDI (quelques fichiers sauvegardés pour écoute) ;
- tokens par fichier, tokens par note, taille du vocabulaire, échecs ;
- fidélité : notes conservées, erreur de début et de hauteur.

Usage : venv/bin/python scripts/test_tokenizer.py [--n-aria 500] [--n-musescore 50]
"""

import argparse
import json
import random
import time
import traceback
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from ariautils.midi import MidiDict
from ariautils.tokenizer import AbsTokenizer

ROOT = Path(__file__).resolve().parent.parent
ARIA = ROOT / "data/aria-midi/raw/aria-midi-v1-pruned-ext/data"
MUSESCORE = ROOT / "musescore_midi_files"
OUT = ROOT / "outputs/tokenizer_test"

TOK = None


def _init():
    global TOK
    TOK = AbsTokenizer()


def notes_ms(md: MidiDict):
    """Liste (début_ms, hauteur) des notes d'un MidiDict."""
    return sorted(
        (md.tick_to_ms(n["data"]["start"]), n["data"]["pitch"])
        for n in md.note_msgs
    )


def process(args):
    path, source, save_dir = args
    res = {"path": str(path), "source": source}
    try:
        t0 = time.perf_counter()
        md = MidiDict.from_midi(path)
        seq = TOK.tokenize(md)
        ids = TOK.encode(seq)
        res["t_tok"] = time.perf_counter() - t0
        md2 = TOK.detokenize(TOK.decode(ids))

        kinds = Counter(
            t[0] if isinstance(t, tuple) else t for t in seq
        )
        a, b = notes_ms(md), notes_ms(md2)
        res.update(
            n_tokens=len(ids),
            n_notes_in=len(a),
            n_notes_out=len(b),
            n_time_tok=kinds.get("<T>", 0),
            n_unk=kinds.get("<U>", 0),
            duration_s=TOK.calc_length_ms(seq) / 1000,
            prefix=[t for t in seq if isinstance(t, tuple) and t[0] == "prefix"],
        )
        # Fidélité : même multiset de hauteurs, et décalage des débuts
        # (la séquence démarre à 0 ms : on retire le silence initial).
        if a and b:
            off_a, off_b = a[0][0], b[0][0]
            pa = Counter(p for _, p in a)
            pb = Counter(p for _, p in b)
            res["pitch_match"] = sum((pa & pb).values()) / max(len(a), 1)
            if len(a) == len(b):
                err = [abs((x[0] - off_a) - (y[0] - off_b)) for x, y in zip(a, b)]
                res["onset_err_ms_mean"] = float(np.mean(err))
                res["onset_err_ms_max"] = float(np.max(err))
        if save_dir is not None:
            stem = Path(path).stem
            md2.to_midi().save(save_dir / f"{source}_{stem}_roundtrip.mid")
            md.to_midi().save(save_dir / f"{source}_{stem}_original.mid")
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["trace"] = traceback.format_exc(limit=3)
    return res


def summarize(rows, name):
    ok = [r for r in rows if "error" not in r]
    print(f"\n=== {name} : {len(ok)}/{len(rows)} réussis ===")
    if not ok:
        return {}
    def q(key):
        v = np.array([r[key] for r in ok if key in r], dtype=float)
        return {k: round(float(x), 2) for k, x in
                zip(["min", "p10", "med", "moy", "p90", "max"],
                    [v.min(), *np.quantile(v, [.1, .5]), v.mean(),
                     np.quantile(v, .9), v.max()])}
    s = {
        "fichiers": len(rows),
        "echecs": len(rows) - len(ok),
        "tokens_par_fichier": q("n_tokens"),
        "duree_s": q("duration_s"),
        "tokens_total": int(sum(r["n_tokens"] for r in ok)),
        "notes_total": int(sum(r["n_notes_in"] for r in ok)),
        "tokens_par_note": round(sum(r["n_tokens"] for r in ok)
                                 / max(1, sum(r["n_notes_in"] for r in ok)), 3),
        "tokens_par_seconde": round(sum(r["n_tokens"] for r in ok)
                                    / max(1e-9, sum(r["duration_s"] for r in ok)), 1),
        "notes_perdues_pct": round(100 * (1 - sum(r["n_notes_out"] for r in ok)
                                          / max(1, sum(r["n_notes_in"] for r in ok))), 3),
        "pitch_match_moy": round(float(np.mean([r["pitch_match"] for r in ok
                                                 if "pitch_match" in r])), 4),
        "onset_err_ms_moy": round(float(np.mean([r["onset_err_ms_mean"] for r in ok
                                                  if "onset_err_ms_mean" in r] or [0])), 2),
        "fichiers_avec_<U>": sum(1 for r in ok if r["n_unk"]),
        "temps_tok_ms_moy": round(1000 * float(np.mean([r["t_tok"] for r in ok])), 1),
        "prefixes": Counter(str(p) for r in ok for p in r["prefix"]).most_common(10),
    }
    for k, v in s.items():
        print(f"  {k}: {v}")
    errs = Counter(r["error"].split(":")[0] for r in rows if "error" in r)
    if errs:
        print("  erreurs :", errs.most_common())
        print(next(r["trace"] for r in rows if "error" in r))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-aria", type=int, default=500)
    ap.add_argument("--n-musescore", type=int, default=50)
    ap.add_argument("--n-save", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    aria = sorted(ARIA.glob("*/*.mid"))
    ms = sorted(MUSESCORE.glob("*.mid"))
    aria = rng.sample(aria, min(args.n_aria, len(aria)))
    ms = rng.sample(ms, min(args.n_musescore, len(ms)))
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = [(p, "aria", OUT if i < args.n_save else None) for i, p in enumerate(aria)]
    jobs += [(p, "musescore", OUT if i < args.n_save else None) for i, p in enumerate(ms)]

    _init()
    print("Taille du vocabulaire AbsTokenizer :", TOK.vocab_size)
    print("Config :", {k: TOK.config[k] for k in
                      ["abs_time_step_ms", "max_dur_ms", "time_step_ms",
                       "velocity_quantization_step", "include_pedal"]})

    with Pool(initializer=_init) as pool:
        rows = pool.map(process, jobs, chunksize=4)

    report = {
        "vocab_size": TOK.vocab_size,
        "aria": summarize([r for r in rows if r["source"] == "aria"], "Aria-MIDI"),
        "musescore": summarize([r for r in rows if r["source"] == "musescore"], "MuseScore"),
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with open(OUT / "rows.jsonl", "w") as f:
        for r in rows:
            r.pop("trace", None)
            r["prefix"] = [list(p) for p in r.get("prefix", [])]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nRapport : {OUT / 'report.json'} ; MIDI à écouter dans {OUT}")


if __name__ == "__main__":
    main()
