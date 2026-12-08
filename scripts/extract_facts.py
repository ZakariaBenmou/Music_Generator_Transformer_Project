"""Fiches de faits par morceau, pour l'étape texte -> partition.

Pour chaque fichier MIDI (Aria, MuseScore), calcule des faits musicaux
vérifiables, qui serviront à faire rédiger des descriptions par un LLM puis à
vérifier qu'une génération respecte sa description :
  durée, nombre de notes, densité (notes/s), tessiture et registre,
  polyphonie moyenne, part d'accords, durée médiane des notes (articulation),
  vélocité et nuance, part du temps avec pédale,
  tonalité estimée (profils de Krumhansl-Kessler, avec confiance),
  tempo estimé (autocorrélation des attaques, avec confiance) et régularité rythmique.
Pour MuseScore, ajoute la tonalité, la mesure et le tempo écrits dans le fichier
(meta_*), qui servent aussi à valider les estimateurs (--validate).
Les métadonnées (genre, compositeur, titre…) viennent de data/splits/*.tsv.

Sortie : data/facts/<source>/chunk_00000.jsonl (une fiche par ligne), reprise possible.
Usage (pendant un entraînement : service séparé, mémoire bornée, priorité basse) :
  systemd-run --user --unit=facts-aria --collect -p WorkingDirectory=$PWD -p MemoryMax=6G -p Nice=10 \
      bash -c 'venv/bin/python scripts/extract_facts.py --source aria --workers 4 >> outputs/facts_aria.log 2>&1'
  venv/bin/python scripts/extract_facts.py --source musescore --validate
"""

import argparse
import csv
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/facts"

PC_NAMES = ["do", "do#", "ré", "mi♭", "mi", "fa", "fa#", "sol", "la♭", "la", "si♭", "si"]
MIDO_KEYS = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
             "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11}
# Profils de Krumhansl-Kessler (majeur, mineur), tonique en position 0
KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
META_FIELDS = ["genre", "composer", "music_period", "form", "difficulty", "performer",
               "opus", "piece_number", "key_signature"]


def key_name(tonic, mode):
    return f"{PC_NAMES[tonic]} {'majeur' if mode == 'maj' else 'mineur'}"


def estimate_key(pitch, dur_ms):
    """Histogramme des classes de hauteur pondéré par la durée, corrélé aux 24 profils."""
    h = np.bincount(pitch % 12, weights=np.minimum(dur_ms, 2000), minlength=12)
    if h.sum() == 0:
        return None
    scores = []
    for mode, prof in (("maj", KK_MAJ), ("min", KK_MIN)):
        for t in range(12):
            scores.append((np.corrcoef(h, np.roll(prof, t))[0, 1], t, mode))
    scores.sort(reverse=True)
    (r1, t1, m1), (r2, _, _) = scores[0], scores[1]
    return {"tonalite": key_name(t1, m1), "tonique": int(t1), "mode": m1,
            "confiance": round(float(r1), 3), "marge": round(float(r1 - r2), 3)}


def onset_groups(on_ms, gap=30):
    """Regroupe les attaques quasi simultanées (accords) : renvoie (temps, taille)."""
    o = np.sort(on_ms)
    new = np.concatenate([[True], np.diff(o) > gap])
    starts = o[new]
    sizes = np.diff(np.concatenate([np.flatnonzero(new), [len(o)]]))
    return starts, sizes


def estimate_tempo(group_t, group_n, lo=40, hi=200, center=120):
    """Autocorrélation de la courbe d'attaques (pas de 10 ms) avec un a priori
    log-normal centré sur `center` bpm (à la Ellis 2007). Renvoie bpm, confiance."""
    keep = group_t < group_t[0] + 600_000  # 10 premières minutes : mémoire bornée
    group_t, group_n = group_t[keep], group_n[keep]
    if len(group_t) < 16:
        return None
    step = 10
    t = ((group_t - group_t[0]) / step).astype(int)
    x = np.zeros(t[-1] + 1)
    np.add.at(x, t, np.sqrt(group_n))
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)  # lissage ~20 ms
    x = np.convolve(x, k, mode="same")
    x = x - x.mean()
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    f = np.fft.rfft(x, n)
    ac = np.fft.irfft(f * np.conj(f), n)[: len(x)]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lags = np.arange(int(60000 / hi / step), min(int(60000 / lo / step) + 1, len(ac)))
    if len(lags) < 3:
        return None
    bpm = 60000 / (lags * step)
    w = np.exp(-0.5 * (np.log2(bpm / center) / 0.9) ** 2)
    s = ac[lags] * w
    i = int(np.argmax(s))
    return {"bpm": round(float(bpm[i]), 1), "confiance": round(float(ac[lags[i]]), 3)}


SIMPLE_RATIOS = np.log(np.array([1, 2, 3, 4, 1 / 2, 1 / 3, 1 / 4, 3 / 2, 2 / 3]))


def regularity(group_t):
    """Part des intervalles successifs entre attaques dont le rapport est simple
    (1, 2, 3, 4, 1/2, 2/3…) à 6 % près. Indépendant du tempo estimé.
    Validé : médiane 0,97 sur MuseScore (quantifié), 0,37 sur Aria (joué).
    (Une première version par grille de doubles croches dérivait avec la
    moindre erreur de tempo : médiane 0,32 sur MuseScore.)"""
    ioi = np.diff(group_t)
    ioi = ioi[ioi > 40]
    if len(ioi) < 8:
        return None
    r = np.log(ioi[1:] / ioi[:-1])
    d = np.min(np.abs(r[:, None] - SIMPLE_RATIOS[None, :]), axis=1)
    return round(float(np.mean(d < np.log(1.06))), 3)


def nuance(v):
    for lim, name in ((40, "pp"), (55, "p"), (70, "mp"), (85, "mf"), (100, "f")):
        if v < lim:
            return name
    return "ff"


def facts_for(path, with_meta=False):
    from ariautils.midi import MidiDict
    md = MidiDict.from_midi(ROOT / path)
    # part du temps avec pédale, avant de l'intégrer aux durées
    ped = sorted((md.tick_to_ms(p["tick"]), p["data"]) for p in md.pedal_msgs)
    md.resolve_pedal()
    notes = md.note_msgs
    if len(notes) < 8:
        return {"erreur": "trop_peu_de_notes", "notes": len(notes)}
    on = np.array([md.tick_to_ms(n["data"]["start"]) for n in notes], dtype=float)
    off = np.array([md.tick_to_ms(n["data"]["end"]) for n in notes], dtype=float)
    pitch = np.array([n["data"]["pitch"] for n in notes])
    vel = np.array([n["data"]["velocity"] for n in notes], dtype=float)
    dur = np.maximum(off - on, 1)
    t0, t1 = on.min(), off.max()
    span_s = max((t1 - t0) / 1000, 1e-3)
    if span_s > 3 * 3600:  # fichier aberrant (tempo ou ticks corrompus) : rien de fiable à en tirer
        return {"erreur": "duree_aberrante", "duree_s": round(span_s)}

    ped_ms, last_on = 0.0, None
    for t, state in ped:
        if state and last_on is None:
            last_on = t
        elif not state and last_on is not None:
            ped_ms += t - last_on
            last_on = None
    if last_on is not None:
        ped_ms += t1 - last_on

    # au plus 20 000 instants (pas de 50 ms, élargi pour les longs morceaux) ;
    # surtout pas np.arange(...)[:20000], qui alloue toute la grille avant de couper
    grid = np.linspace(t0, t1, int(min(20000, (t1 - t0) // 50 + 1)))
    son, soff = np.sort(on), np.sort(off)
    poly = np.searchsorted(son, grid, "right") - np.searchsorted(soff, grid, "right")
    gt, gn = onset_groups(on)

    f = {
        "duree_s": round(span_s, 1),
        "notes": int(len(notes)),
        "densite_notes_s": round(len(notes) / span_s, 2),
        "tessiture": [int(pitch.min()), int(pitch.max())],
        "hauteur_p10_p90": [int(np.percentile(pitch, 10)), int(np.percentile(pitch, 90))],
        "hauteur_moy": round(float(pitch.mean()), 1),
        "polyphonie_moy": round(float(poly.mean()), 2),
        "part_accords": round(float(np.mean(gn >= 3)), 3),
        "duree_note_med_ms": int(np.median(dur)),
        "part_notes_courtes": round(float(np.mean(dur < 150)), 3),
        "velocite_moy": round(float(vel.mean()), 1),
        "velocite_ecart": round(float(vel.std()), 1),
        "nuance": nuance(vel.mean()),
        "part_pedale": round(float(min(ped_ms / max(t1 - t0, 1), 1.0)), 3),
        "tonalite_estimee": estimate_key(pitch, dur),
        "tempo_estime": estimate_tempo(gt, gn),
    }
    f["regularite_rythmique"] = regularity(gt)
    if with_meta:
        f.update(midi_meta(ROOT / path))
    return f


def midi_meta(path):
    """Tonalité, mesure et premier tempo écrits dans le fichier (MuseScore)."""
    import mido
    m = mido.MidiFile(path)
    meta = {}
    for tr in m.tracks:
        for msg in tr:
            if msg.type == "key_signature" and "meta_tonalite" not in meta:
                k = msg.key
                mode = "min" if k.endswith("m") else "maj"
                meta["meta_tonalite"] = key_name(MIDO_KEYS[k.rstrip("m")], mode)
            elif msg.type == "time_signature" and "meta_mesure" not in meta:
                meta["meta_mesure"] = f"{msg.numerator}/{msg.denominator}"
            elif msg.type == "set_tempo" and "meta_bpm" not in meta:
                meta["meta_bpm"] = round(mido.tempo2bpm(msg.tempo), 1)
    return meta


def _worker_init():
    """En cas de manque de mémoire, ces workers doivent partir avant l'entraînement."""
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass


def process_chunk(job):
    out_path, rows, with_meta = job
    out_path = Path(out_path)
    if out_path.exists():
        return 0, Counter()
    st = Counter()
    lines = []
    for r in rows:
        rec = {k: v for k, v in r.items() if v not in ("", None)}
        try:
            rec["faits"] = facts_for(r["path"], with_meta)
            st["erreur" if "erreur" in rec["faits"] else "ok"] += 1
        except Exception as e:  # noqa: BLE001
            rec["faits"] = {"erreur": f"{type(e).__name__}: {e}"[:200]}
            st["exception"] += 1
        lines.append(json.dumps(rec, ensure_ascii=False))
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, out_path)
    return len(rows), st


def load_rows(source):
    with open(ROOT / f"data/splits/{source}.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if source == "musescore":
        for r in rows:
            stem = Path(r["path"]).stem
            parts = stem.split(" - ")
            r["titre"] = parts[-1].strip()
            if len(parts) > 1:
                r["auteur"] = " - ".join(parts[:-1]).strip()
    keep = ["path", "split", "group", "titre", "auteur", "file_id", "segment", "audio_score"] + META_FIELDS
    return [{k: r.get(k, "") for k in keep if k in r} for r in rows]


def validate(out_dir):
    """Compare les estimations aux méta-données écrites (MuseScore)."""
    recs = [json.loads(l) for p in sorted(out_dir.glob("chunk_*.jsonl")) for l in open(p)]
    k_ok = k_rel = k_n = t_ok = t_oct = t_n = 0
    for r in recs:
        f = r["faits"]
        if "erreur" in f:
            continue
        ke, km = f.get("tonalite_estimee"), f.get("meta_tonalite")
        if ke and km:
            k_n += 1
            k_ok += ke["tonalite"] == km
            # même armure : tonalité relative (do majeur / la mineur)
            tm, mm = km.rsplit(" ", 1)
            t_meta = PC_NAMES.index(tm)
            rel = (t_meta + 9) % 12 if mm == "majeur" else (t_meta + 3) % 12
            k_rel += ke["tonique"] == rel and ke["mode"] != ("maj" if mm == "majeur" else "min")
        te, tm = f.get("tempo_estime"), f.get("meta_bpm")
        if te and tm:
            t_n += 1
            ratio = te["bpm"] / tm
            t_ok += abs(ratio - 1) < 0.08
            t_oct += min(abs(ratio - x) / x for x in (0.5, 2 / 3, 1, 1.5, 2, 3)) < 0.08
    # MuseScore n'écrit que l'armure (toujours « majeur ») : seule la bonne armure
    # (tonalité exacte ou relative) est mesurable, pas le mode.
    res = {
        "armure_correcte": round((k_ok + k_rel) / max(k_n, 1), 3),
        "tempo_a_8pct": round(t_ok / max(t_n, 1), 3),
        "tempo_a_8pct_a_x2_x3_pres": round(t_oct / max(t_n, 1), 3),
        "n_tonalite": k_n, "n_tempo": t_n,
    }
    print("Validation sur les méta-données MuseScore :", json.dumps(res, ensure_ascii=False))
    (out_dir / "validation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["aria", "musescore"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()

    rows = load_rows(a.source)
    if a.limit:
        rows = rows[: a.limit]
    d = OUT / a.source
    d.mkdir(parents=True, exist_ok=True)
    cs = min(a.chunk_size, max(50, len(rows) // (4 * a.workers)))
    jobs = [(str(d / f"chunk_{i // cs:05d}.jsonl"), rows[i:i + cs], a.source == "musescore")
            for i in range(0, len(rows), cs)]
    print(f"{a.source}: {len(rows)} fichiers, {len(jobs)} morceaux, {a.workers} workers", flush=True)
    t0, done, st = time.time(), 0, Counter()
    _worker_init()
    with Pool(a.workers, initializer=_worker_init, maxtasksperchild=20) as pool:
        for k, (n, s) in enumerate(pool.imap_unordered(process_chunk, jobs), 1):
            done += n
            st.update(s)
            if k % 10 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"[{k}/{len(jobs)}] {done} fichiers, {done / max(el, 1e-9):.0f}/s, "
                      f"{el / 60:.1f} min, {dict(st)}", flush=True)
    if a.validate:
        validate(d)


if __name__ == "__main__":
    main()
