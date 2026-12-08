"""Tags de conditionnement par fichier (étape texte → partition, version « tags »).

Sorties dans data/tags/ :
  tags.tsv         une ligne par fichier (Aria + MuseScore) : chemin, source, split et un tag par
                   colonne (vide = inconnu, le tag est alors omis à l'entraînement) ;
  thresholds.json  seuils utilisés pour les tags techniques.

Tags d'origine (« principaux ») :
  genre, period, form, difficulty : métadonnées Aria ; titres annotés pour MuseScore
                                     (data/tags/musescore_titles.tsv, confiance haute ou moyenne) ;
  media, region : table des compositeurs Aria (data/tags/aria_composers.tsv), sinon media
                  déduit du genre quand c'est sans ambiguïté ; titres annotés pour MuseScore.
Tags calculés depuis les fiches de faits (data/facts/) :
  speed      notes par seconde, 5 niveaux (quintiles d'Aria)           [principal]
  dynamics   vélocité moyenne, 3 niveaux (terciles d'Aria) ; Aria seulement : dans MuseScore,
             la vélocité est celle de l'export, pas un choix musical    [principal]
  length     durée, 3 niveaux                                           [principal]
  polyphony  notes simultanées, 3 niveaux                               [avancé]
  register   hauteur moyenne, 3 niveaux                                 [avancé]
  complexity moyenne des rangs de densité, polyphonie, étendue et part de notes courtes,
             3 niveaux                                                  [avancé]
  key, mode  seulement si l'estimation est sûre : Aria, confiance ≥ 0,9 et marge ≥ 0,05
             (≈ 91 % d'armures correctes mesurées sur MuseScore) ; MuseScore, si l'estimation
             est compatible avec l'armure écrite dans le fichier         [avancé]
  style      performance (Aria) / score (MuseScore)                     [avancé]
Les seuils sont des quantiles du split d'entraînement d'Aria.

Usage : venv/bin/python scripts/build_tags.py   (≈ 2 min ; lancer avec MemoryMax=4G)
"""

import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAGS = ROOT / "data/tags"
COLS = ["genre", "period", "form", "difficulty", "media", "region", "speed", "dynamics", "length",
        "polyphony", "register", "complexity", "key", "mode", "style"]
KEYS = ["c", "c#", "d", "eb", "e", "f", "f#", "g", "ab", "a", "bb", "b"]
PC_FR = ["do", "do♯", "ré", "mi♭", "mi", "fa", "fa♯", "sol", "la♭", "la", "si♭", "si"]
GENRE_MEDIA = {"classical": "concert", "pop": "mainstream", "rock": "mainstream", "jazz": "mainstream",
               "blues": "mainstream", "ragtime": "mainstream", "folk": "traditional"}
LEVELS = {"speed": ["very_calm", "calm", "moderate", "lively", "very_lively"],
          "dynamics": ["soft", "medium", "loud"], "length": ["short", "medium", "long"],
          "polyphony": ["thin", "medium", "thick"], "register": ["low", "mid", "high"],
          "complexity": ["simple", "medium", "complex"]}
KEY_MIN_CONF, KEY_MIN_MARGIN = 0.9, 0.05


def slug(s):
    return re.sub(r"\s+", "_", s.strip().lower())


def load_facts(src):
    out = {}
    for p in sorted(glob.glob(str(ROOT / f"data/facts/{src}/*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            if "erreur" not in r["faits"]:
                out[r["path"]] = r["faits"]
    return out


def raw(f):
    """Grandeurs utilisées pour les tags techniques."""
    return [f["densite_notes_s"], f["velocite_moy"], f["duree_s"], f["polyphonie_moy"],
            f["hauteur_moy"], f["tessiture"][1] - f["tessiture"][0], f["part_notes_courtes"]]


def level(x, cuts, names):
    return names[int(np.searchsorted(cuts, x, side="right"))]


def key_tags(f, source):
    k = f.get("tonalite_estimee")
    if not k:
        return "", ""
    if source == "aria":
        ok = k["confiance"] >= KEY_MIN_CONF and k["marge"] >= KEY_MIN_MARGIN
    else:
        sig = f.get("meta_tonalite", "")
        t = sig.rsplit(" ", 1)[0] if sig else ""
        ok = t in PC_FR and ((k["tonique"] == PC_FR.index(t) and k["mode"] == "maj")
                             or (k["tonique"] == (PC_FR.index(t) + 9) % 12 and k["mode"] == "min"))
    return (KEYS[k["tonique"]], "major" if k["mode"] == "maj" else "minor") if ok else ("", "")


def main():
    aria_rows = list(csv.DictReader(open(ROOT / "data/splits/aria.tsv"), delimiter="\t"))
    ms_rows = list(csv.DictReader(open(ROOT / "data/splits/musescore.tsv"), delimiter="\t"))
    comp = {r["composer"]: r for r in csv.DictReader(open(TAGS / "aria_composers.tsv"), delimiter="\t")}
    titles = {r["path"]: r for r in csv.DictReader(open(TAGS / "musescore_titles.tsv"), delimiter="\t")}
    facts = {**load_facts("aria"), **load_facts("musescore")}

    # ---- seuils : quantiles du split d'entraînement d'Aria
    A = np.array([raw(facts[r["path"]]) for r in aria_rows
                  if r["split"] == "train" and r["path"] in facts])
    q = lambda col, n: [float(v) for v in np.percentile(A[:, col], np.linspace(0, 100, n + 1)[1:-1])]
    cuts = {"speed": q(0, 5), "dynamics": q(1, 3), "length": q(2, 3), "polyphony": q(3, 3),
            "register": q(4, 3)}
    sorted_cols = {c: np.sort(A[:, c]) for c in (0, 3, 5, 6)}

    def cx_score(v):
        return float(np.mean([np.searchsorted(sorted_cols[c], v[c]) / len(A) for c in (0, 3, 5, 6)]))

    cx = np.array([cx_score(v) for v in A[np.random.default_rng(0).choice(len(A), 50_000, replace=False)]])
    cuts["complexity"] = [float(v) for v in np.percentile(cx, [100 / 3, 200 / 3])]
    (TAGS / "thresholds.json").write_text(json.dumps(
        {"source": "quantiles du split train d'Aria", "colonnes": "densité notes/s, vélocité, durée s, "
         "polyphonie, hauteur moyenne ; complexité = rang moyen", "seuils": cuts, "niveaux": LEVELS,
         "tonalite": {"aria": [KEY_MIN_CONF, KEY_MIN_MARGIN], "musescore": "compatible avec l'armure"}},
        indent=1, ensure_ascii=False))

    def tech(f, source):
        v = raw(f)
        t = {name: level(v[i], cuts[name], LEVELS[name])
             for name, i in (("speed", 0), ("length", 2), ("polyphony", 3), ("register", 4))}
        t["dynamics"] = level(v[1], cuts["dynamics"], LEVELS["dynamics"]) if source == "aria" else ""
        t["complexity"] = level(cx_score(v), cuts["complexity"], LEVELS["complexity"])
        t["key"], t["mode"] = key_tags(f, source)
        return t

    with open(TAGS / "tags.tsv", "w", newline="") as fo:
        w = csv.writer(fo, delimiter="\t")
        w.writerow(["path", "source", "split"] + COLS)
        for r in aria_rows:
            c = comp.get(r["composer"], {})
            genre = slug(r["genre"]) if r["genre"] else ""
            t = {"genre": genre, "period": slug(r["music_period"]) if r["music_period"] else "",
                 "form": slug(r["form"]) if r["form"] else "",
                 "difficulty": slug(r["difficulty"]) if r["difficulty"] else "",
                 "media": c.get("media") or GENRE_MEDIA.get(genre, ""), "region": c.get("region", ""),
                 "style": "performance"}
            if r["path"] in facts:
                t.update(tech(facts[r["path"]], "aria"))
            w.writerow([r["path"], "aria", r["split"]] + [t.get(k, "") for k in COLS])
        for r in ms_rows:
            a = titles.get(r["path"], {})
            good = a.get("confiance") in ("haute", "moyenne")
            t = {k: (a.get(k, "") if good else "") for k in ("genre", "period", "form", "media", "region")}
            t["style"] = "score"
            if r["path"] in facts:
                t.update(tech(facts[r["path"]], "musescore"))
            w.writerow([r["path"], "musescore", r["split"]] + [t.get(k, "") for k in COLS])

    # ---- résumé
    rows = list(csv.DictReader(open(TAGS / "tags.tsv"), delimiter="\t"))
    print("seuils :", json.dumps(cuts))
    for src in ("aria", "musescore"):
        sub = [x for x in rows if x["source"] == src]
        print(f"\n{src} ({len(sub)} fichiers) — part renseignée par tag :")
        print("  " + ", ".join(f"{k} {np.mean([bool(x[k]) for x in sub]):.0%}" for k in COLS))
    vals = sorted({f"{k}={x[k]}" for x in rows for k in COLS if x[k]})
    print(f"\n{len(vals)} valeurs de tags distinctes au total")


if __name__ == "__main__":
    main()
