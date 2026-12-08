"""Génère des morceaux de piano à partir de tags, en ligne de commande (même moteur que l'interface app.py).

Modèle : runs/aria_tags2/final (aria-medium-base affiné). Le style est porté par le début du morceau :
  --mode juge   (défaut) le modèle écrit son début par étapes de 5 s ; à chaque étape, le juge
                (mesures + scripts/judge.py) garde le candidat qui porte le mieux les tags ;
  --mode amorce début d'un vrai morceau portant les tags (usage personnel : données CC-BY-NC-SA / MuseScore) ;
  --mode libre  aucun contrôle du style.
La suite est générée par tranches de 10 s, régénérées si elles bouclent (app.AriaGen.continue_without_loops).

Exemples :
  venv/bin/python scripts/generate_aria.py --preset "Valse romantique" -o outputs/cli/
  venv/bin/python scripts/generate_aria.py --genre film --speed calm --dynamics soft --n 3 --wav -o outputs/cli/
  venv/bin/python scripts/generate_aria.py --list
Chaque morceau : <nom>.mid (+ .wav avec --wav, synthèse simple) et <nom>.json (tags, graine, début, mesures).
Prévoir ~2 Go de VRAM ; lancer à côté d'un entraînement avec systemd-run --user -p MemoryMax=6G.
"""

import argparse
import json
import random
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import app  # noqa: E402  (AriaGen, CHOICES, PRESETS, synth, measure)
import extract_facts as ef  # noqa: E402


def write_wav(path, sr, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for c, vals in app.CHOICES.items():
        ap.add_argument(f"--{c}", choices=vals, help=app.LABELS[c])
    ap.add_argument("--preset", choices=list(app.PRESETS), help="préréglage (les tags donnés en plus le complètent)")
    ap.add_argument("--mode", choices=["juge", "amorce", "libre"], default="juge")
    ap.add_argument("--debut", type=int, default=15, help="durée du début contrôlé, en secondes (multiple de 5)")
    ap.add_argument("--candidats", type=int, default=8, help="candidats par étape de 5 s (mode juge)")
    ap.add_argument("--tokens", type=int, default=2048, help="tokens de la suite (≈ 3 par note, max ≈ 8 000)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, help="graine du premier morceau (au hasard par défaut) ; +1 par morceau")
    ap.add_argument("--n", type=int, default=1, help="nombre de morceaux")
    ap.add_argument("-o", "--out", default="outputs/cli", help="dossier de sortie")
    ap.add_argument("--wav", action="store_true", help="écrit aussi un WAV (synthèse simple)")
    ap.add_argument("--model", default="runs/aria_tags2/final")
    ap.add_argument("--list", action="store_true", help="affiche les tags et préréglages, puis quitte")
    a = ap.parse_args()

    if a.list:
        for c, vals in app.CHOICES.items():
            print(f"--{c:10} {' | '.join(vals)}")
        print("\npréréglages :")
        for k, v in app.PRESETS.items():
            print(f"  {k!r}: {v}")
        return
    tags = dict(app.PRESETS.get(a.preset, {}))
    tags.update({c: getattr(a, c) for c in app.CHOICES if getattr(a, c)})
    if a.mode == "amorce":
        print("mode amorce : le début vient d'un vrai morceau (Aria-MIDI / MuseScore) → usage personnel seulement")

    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    app.OUT = out  # fichier temporaire des candidats
    t = time.time()
    gen = app.AriaGen(ROOT / a.model)
    print(f"modèle chargé en {time.time() - t:.0f} s ; tags : {tags or '(aucun)'}", flush=True)
    seed0 = a.seed if a.seed is not None else random.randrange(1_000_000)

    def progress(frac, desc=""):
        print(f"\r  {desc:40}", end="", flush=True)

    for i in range(a.n):
        seed = seed0 + i
        t = time.time()
        ids, n_new, _, head = gen.run(tags, a.tokens, a.temperature, a.top_p, 1.0, seed, progress,
                                      a.debut, a.mode, a.candidats)
        md = gen.to_md(ids)
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{a.mode}_seed{seed}"
        f_mid = out / f"{name}.mid"
        md.to_midi().save(f_mid)
        facts = ef.facts_for(f_mid)
        cuts = json.loads((ROOT / "data/tags/thresholds.json").read_text())["seuils"]
        got = app.measure(facts, cuts, app.rank_grid()) if "erreur" not in facts else {}
        rec = dict(fichier=f_mid.name, modele=a.model, tags=tags, mode=a.mode, graine=seed, tokens=n_new,
                   temperature=a.temperature, top_p=a.top_p, debut=gen.prime_info, boucles=gen.loop_info,
                   mesure=got, notes=facts.get("notes"), duree_s=facts.get("duree_s"))
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float))
        if a.wav:
            write_wav(out / f"{name}.wav", *app.synth(md))
        ok = [f"{c} {'✓' if got.get(c) == v else '✗ (' + str(got.get(c)) + ')'}" for c, v in tags.items()
              if c in app.MEASURED]
        print(f"\r{f_mid.relative_to(ROOT) if f_mid.is_relative_to(ROOT) else f_mid} : "
              f"{facts.get('notes')} notes, {facts.get('duree_s', 0):.0f} s, en {time.time() - t:.0f} s"
              + (f" ; {', '.join(ok)}" if ok else ""), flush=True)
    (out / "_candidat.mid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
