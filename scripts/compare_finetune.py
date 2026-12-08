"""Comparaison avant / après affinage : modèle pré-entraîné contre modèle affiné sur MuseScore.

Lit ce que produit run_compare_finetune.sh :
  - outputs/compare_baseline_1b.json et outputs/compare_baseline_ft.json : pertes par type de
    token (mêmes cibles, avec aria-medium-base en référence) ;
  - outputs/gen_cmp/<modèle>_<mode>/ : continuations (mêmes débuts de morceaux, même graine)
    et morceaux générés de zéro, pour chacun des deux modèles.
Calcule les médianes des statistiques de génération (report.json) et, avec extract_facts,
la régularité rythmique et l'écart de vélocité des MIDI : une partition MuseScore est
très régulière (médiane 0,97) aux vélocités presque constantes, une interprétation Aria
beaucoup moins (0,37).

Usage : venv/bin/python scripts/compare_finetune.py  → outputs/compare_finetune.json
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import extract_facts as ef  # noqa: E402

GEN = ROOT / "outputs/gen_cmp"
MODELS = {"pretrain": "pré-entraîné", "finetune": "affiné"}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 3) if xs else None


def gen_summary(d: Path):
    rep = json.loads((d / "report.json").read_text())
    out = {}
    for src in ("aria", "musescore", "scratch"):
        recs = [r for r in rep if r["nom"].startswith(src)]
        if not recs:
            continue
        g = [r["suite_generee"] for r in recs if r.get("valide")]
        row = {"n": len(recs), "valides": len(g),
               "fin_naturelle": sum(r["tokens_generes"] < 2048 for r in recs)}
        for k in ("polyphonie", "duree_note_med_ms", "densite_notes_s"):
            row[k] = med([s.get(k) for s in g])
        # régularité et vélocité sur le fichier généré (début donné compris en mode continue)
        facts = [ef.facts_for(d / f"{r['nom']}_genere.mid") for r in recs if r.get("valide")]
        row["regularite"] = med([f.get("regularite_rythmique") for f in facts])
        row["velocite_ecart"] = med([f.get("velocite_ecart") for f in facts])
        if src != "scratch":
            real = [r["suite_reelle"] for r in recs if "suite_reelle" in r]
            rf = [ef.facts_for(d / f"{r['nom']}_original.mid") for r in recs if "suite_reelle" in r]
            row["reel"] = {k: med([s.get(k) for s in real])
                           for k in ("polyphonie", "duree_note_med_ms", "densite_notes_s")}
            row["reel"]["regularite"] = med([f.get("regularite_rythmique") for f in rf])
            row["reel"]["velocite_ecart"] = med([f.get("velocite_ecart") for f in rf])
        out[src] = row
    return out


def main():
    res = {"pertes": {}, "generation": {}}
    for m, f in (("pretrain", "compare_baseline_1b.json"), ("finetune", "compare_baseline_ft.json")):
        p = ROOT / "outputs" / f
        if p.exists():
            r = json.loads(p.read_text())["resultats"]
            res["pertes"][m] = {s: r[s]["nous_midi"] for s in r}
            res["pertes"]["aria_medium"] = {s: r[s]["aria_medium"] for s in r}
    for m in MODELS:
        res["generation"][m] = {}
        for mode in ("continue", "scratch"):
            d = GEN / f"{m}_{mode}"
            if (d / "report.json").exists():
                res["generation"][m].update(gen_summary(d))

    print("\n== Pertes (nats/token, mêmes cibles)")
    for s in ("musescore", "aria"):
        print(f"-- {s}")
        print(f"{'':14}" + "".join(f"{k:>10}" for k in ("moyenne", "note", "debut", "duree", "temps")))
        for m, lab in (("aria_medium", "aria-medium"), ("pretrain", "pré-entraîné"), ("finetune", "affiné")):
            if m in res["pertes"]:
                v = res["pertes"][m][s]
                print(f"{lab:14}" + "".join(f"{v[k]:>10.3f}" for k in ("moyenne", "note", "debut", "duree", "temps")))
    print("\n== Génération (médianes)")
    keys = ("valides", "fin_naturelle", "polyphonie", "duree_note_med_ms", "densite_notes_s",
            "regularite", "velocite_ecart")
    for src in ("musescore", "aria", "scratch"):
        print(f"-- {src}")
        print(f"{'':14}" + "".join(f"{k[:12]:>13}" for k in keys))
        for m, lab in MODELS.items():
            row = res["generation"].get(m, {}).get(src)
            if row:
                print(f"{lab:14}" + "".join(f"{str(row.get(k)):>13}" for k in keys))
        row = res["generation"].get("pretrain", {}).get(src, {}).get("reel")
        if row:
            print(f"{'vraie suite':14}" + "".join(f"{str(row.get(k, '')):>13}" for k in keys))
    (ROOT / "outputs/compare_finetune.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("\nÉcrit dans outputs/compare_finetune.json")


if __name__ == "__main__":
    main()
