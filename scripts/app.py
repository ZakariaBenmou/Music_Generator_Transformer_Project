"""Interface de test du modèle (Gradio) : tags → morceau de piano.

On choisit des tags dans des listes, le modèle génère un MIDI, que l'on écoute directement
(synthèse de piano simple en numpy, sans dépendance), voit en piano-roll et télécharge.
En plus :
  - préréglages et « tags au hasard » (combinaison réelle tirée des données) ;
  - tableau « demandé / obtenu » pour les tags mesurables (mêmes mesures que eval_tags.py) ;
  - graine affichée (reproductible), température, guidage sans classifieur optionnel, bouton Arrêter ;
  - chaque génération est gardée dans outputs/app/ (MIDI + history.jsonl), avec une note
    subjective de 1 à 5 et un commentaire (ratings.jsonl) pour juger le modèle à l'oreille.

Deux modèles possibles (détectés tout seuls) :
  - runs/aria_tags2/final (par défaut) : aria-medium-base affiné avec les tags (aria_model.py), bien
    meilleure musique ; tags connus : ceux de config["tag_tokens"] (pas de tonalité ni de mode) ;
  - runs/tags/final : notre Qwen3.5 (--model runs/tags/final).
Les tags ayant un effet mesuré (outputs/eval_tags*) sont marqués ✓ ; genre, media, etc. ne sont pas mesurables.

Début du morceau (modèle Aria seulement) : le modèle ignore en pratique ses tags (scripts/tag_loss_test.py),
alors on contrôle le style par le début, que le modèle continue ensuite (marqué en rouge sur le piano-roll) :
  - « généré + juge » (par défaut) : recherche par étapes de 5 s ; à chaque étape le modèle écrit N suites
    candidates du début retenu et on garde celle qui porte le mieux les tags demandés, d'après les mesures techniques (vitesse, nuances, polyphonie, registre, complexité,
    style), le juge scripts/judge.py (genre, époque, forme, difficulté) et la vraisemblance selon le modèle
    (contre les enchaînements chaotiques) ; tags réduits aux valeurs fiables (judge.REDUCED, 04/12) ;
  - « amorce réelle » : début d'un vrai morceau qui porte les tags (Aria-MIDI ou MuseScore). Usage personnel
    seulement : données CC-BY-NC-SA / MuseScore, ne pas diffuser ces morceaux ;
  - « libre » : aucun contrôle.

Usage (serveur local, http://127.0.0.1:7860) :
  systemd-run --user --unit=app-midi --collect -p MemoryMax=6G -p WorkingDirectory=$PWD \
      ./venv/bin/python scripts/app.py [--model runs/tags/final]
"""

import argparse
import csv
import json
import random
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import extract_facts as ef  # noqa: E402
from data_mix import ADVANCED_TAGS, PRIMARY_TAGS  # noqa: E402
from eval_tags import measure, rank_grid  # noqa: E402
from generate import T, to_midi  # noqa: E402
from train import OnlyAllowed  # noqa: E402
from add_tag_tokens_aria import tag_value  # noqa: E402
from aria_model import AriaLM  # noqa: E402
from tokenize_dataset import load_split  # noqa: E402
from train_aria import longest_time_run, piano_generation_ids  # noqa: E402
from judge import REDUCED, TO_MODEL, Judge, features, reduce_tags  # noqa: E402

OUT = ROOT / "outputs/app"

# Tags réduits (04/12) : valeurs que le juge reconnaît bien et assez fréquentes, doublons fusionnés
# (genre + media → genre, film = soundtrack hors anime/jeu vidéo ; modern + contemporary ; sonatine → sonata ;
# prelude_and_fugue → fugue) ; retirés : region, length, complexity, media, valeurs rares (judge.REDUCED).
CHOICES = {
    **REDUCED,
    "speed": ["very_calm", "calm", "moderate", "lively", "very_lively"],
    "dynamics": ["soft", "medium", "loud"],
    "style": ["score", "performance"],
    "polyphony": ["thin", "medium", "thick"],
    "register": ["low", "mid", "high"],
}
LABELS = {
    "genre": "Genre", "period": "Époque", "form": "Forme", "difficulty": "Difficulté", "speed": "Vitesse",
    "dynamics": "Nuances", "style": "Style", "polyphony": "Polyphonie", "register": "Registre",
    "key": "Tonalité", "mode": "Mode",
}
MAIN_UI = ["genre", "period", "form", "difficulty", "speed", "dynamics", "style"]
ADV_UI = ["polyphony", "register"]
MEASURED = ["speed", "dynamics", "style", "polyphony", "register"]  # mesurables sur le MIDI (eval_tags.measure)
ALL_TAGS = PRIMARY_TAGS + ADVANCED_TAGS  # ordre d'écriture dans l'en-tête (Qwen), celui de l'entraînement
NONE = "—"
MODES = {"Généré + juge": "juge", "Amorce réelle": "amorce", "Libre": "libre"}
W_COHERENCE = 2.0  # poids de la vraisemblance typique d'un candidat dans le score du juge
W_REPETITION = 4.0  # pénalité de boucle : W × max(0, rep6 − REP_OK)
W_SHORT = 3.0  # pénalité de notes trop courtes : W × max(0, 1 − durée médiane / SHORT_MS)
SHORT_MS = 150  # vraies médianes : Aria ~580 ms, MuseScore ~385 ; 40-80 ms = débuts « cliquetants » (essai du 04/12)
LOOP_MAX = 0.5  # suite : une tranche de 10 s dont plus de 50 % des motifs redisent les 30 s précédentes est régénérée
LOOP_TRIES = 3  # essais au plus par tranche (on garde le moins répétitif)
REP_OK = 0.4  # rep6 des vrais morceaux : Aria ~0,03, MuseScore ~0,33 (outputs/diag_gen/stats.json)


def top_voice(md):
    """Voix haute : (début en ms, hauteur) de la note la plus aiguë de chaque attaque."""
    top = []
    for s_, p in sorted((md.tick_to_ms(n["data"]["start"]), n["data"]["pitch"]) for n in md.note_msgs):
        if top and top[-1][0] == s_:
            top[-1] = (s_, max(top[-1][1], p))
        else:
            top.append((s_, p))
    return top


def loop_rate(md, t0, t1, lookback=30000):
    """Part des 6-grammes d'intervalles (voix haute) finissant dans [t0, t1[ déjà vus dans les lookback ms
    précédentes ou plus tôt dans la tranche : ~0 pour une suite neuve, ~1 pour une boucle."""
    top = [(s_, p) for s_, p in top_voice(md) if t0 - lookback <= s_ < t1]
    iv = np.diff([p for _, p in top])
    seen, new, rep = set(), 0, 0
    for i in range(len(iv) - 5):
        g = tuple(iv[i:i + 6])
        if top[i + 6][0] >= t0:
            new += 1
            rep += g in seen
        seen.add(g)
    return rep / new if new else 0.0


def rep6(md):
    """Part des 6-grammes d'intervalles de la voix haute déjà vus (0 = aucune redite, 1 = boucle)."""
    top = []
    for s_, p in sorted((n["data"]["start"], n["data"]["pitch"]) for n in md.note_msgs):
        if top and top[-1][0] == s_:
            top[-1] = (s_, max(top[-1][1], p))
        else:
            top.append((s_, p))
    iv = np.diff([p for _, p in top])
    grams = [tuple(iv[i:i + 6]) for i in range(len(iv) - 5)]
    seen, r = set(), 0
    for g in grams:
        r += g in seen
        seen.add(g)
    return r / max(len(grams), 1)


def model_tag(c, v):
    """Tag réduit → token de tag du modèle."""
    c2, v2 = TO_MODEL.get((c, v), (c, v))
    return f"<c:{c2}={tag_value(c2, v2)}>"


def row_tags(r):
    """Tags réduits d'une ligne de tags.tsv (subjectifs réduits + mesurés bruts)."""
    t = reduce_tags(r)
    t.update({c: r[c] for c in MEASURED if r.get(c)})
    return t


PRESETS = {
    "Calme et doux": dict(genre="classical", period="romantic", speed="very_calm", dynamics="soft"),
    "Valse romantique": dict(genre="classical", period="romantic", form="waltz"),
    "Ragtime enjoué": dict(genre="ragtime", speed="lively", style="score"),
    "Musique de film": dict(genre="film"),
    "Pop": dict(genre="pop"),
    "Jazz": dict(genre="jazz", style="performance"),
    "Baroque vif": dict(genre="classical", period="baroque", speed="lively"),
    "Fugue baroque": dict(genre="classical", period="baroque", form="fugue"),
    "Étude virtuose": dict(genre="classical", period="romantic", form="etude", difficulty="advanced",
                           speed="very_lively", dynamics="loud"),
    "Débutant": dict(difficulty="beginner", speed="calm", style="score"),
}


# --------------------------------------------------------------------------- modèles
class Gen:
    """Notre Qwen3.5 (runs/tags/final)."""
    name = "Qwen3.5-0.8B, pré-entraîné sur Aria-MIDI, affiné sur MuseScore puis sur les tags"
    tags = ALL_TAGS
    works = {"speed", "dynamics", "style"}  # effet mesuré (outputs/eval_tags)
    max_tokens, default_tokens = 4000, 1536

    def __init__(self, mdir):
        self.mdir = mdir
        self.tok = AutoTokenizer.from_pretrained(mdir)
        a2q = np.load(mdir / "abs_to_qwen.npy")
        self.q2a = {int(q): i for i, q in enumerate(a2q) if q >= 0}
        self.model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16, device_map="cuda").eval()
        rows = self.model.get_input_embeddings().weight.shape[0]
        self.end_ids = [self.tok.convert_tokens_to_ids("</midi>"), self.tok.eos_token_id]
        self.only = OnlyAllowed(list(self.q2a) + self.end_ids, rows)
        self.start = [self.tok.convert_tokens_to_ids("<midi>"),
                      int(a2q[T.tok_to_id[("prefix", "instrument", "piano")]]), int(a2q[T.tok_to_id["<S>"]])]
        vocab = self.tok.get_vocab()
        for c, vals in CHOICES.items():  # chaque valeur proposée doit être un token connu
            for v in vals:
                assert model_tag(c, v) in vocab, f"{model_tag(c, v)} absent du vocabulaire"
        self.stop = threading.Event()

    def header(self, tags):
        return [self.tok.convert_tokens_to_ids(model_tag(c, tags[c])) for c in ALL_TAGS if tags.get(c)]

    prime_info = loop_info = None

    def run(self, tags, n_tokens, temperature, top_p, cfg, seed, progress, prime_secs=0, mode="libre", n_cand=8):
        head = self.header(tags)
        prompt = head + self.start
        gen, stop = self, self.stop

        class Watch(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                done = input_ids.shape[1] - len(prompt)
                if done % 32 == 0:
                    progress(done / n_tokens, desc=f"{done} / {n_tokens} tokens")
                return stop.is_set()

        kw = dict(do_sample=True, temperature=temperature, top_p=top_p, max_new_tokens=n_tokens, use_cache=True,
                  pad_token_id=gen.tok.eos_token_id, eos_token_id=gen.end_ids,
                  logits_processor=[gen.only], stopping_criteria=[Watch()])
        if cfg > 1 and head:
            kw.update(guidance_scale=cfg, negative_prompt_ids=torch.tensor([self.start], device="cuda"))
        self.stop.clear()
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.no_grad():
            g = self.model.generate(torch.tensor([prompt], device="cuda"), **kw)[0].cpu().numpy()
        new = len(g) - len(prompt)
        return g[len(prompt) - 2:], new, time.time() - t0, self.tok.convert_ids_to_tokens(head)

    def to_md(self, ids):
        return to_midi(ids, self.q2a)


class PrimeBank:
    """Morceaux tokenisés indexés par leurs tags, pour choisir une amorce qui porte les tags demandés."""

    def __init__(self, cols):
        self.cols = cols
        t0 = time.time()
        src, split, codes, self.paths = [], [], {c: [] for c in cols}, []
        self.vocab = {c: {} for c in cols}
        with open(ROOT / "data/tags/tags.tsv") as f:
            for r in csv.DictReader(f, delimiter="	"):
                src.append(r["source"] == "musescore")
                split.append(r["split"])
                self.paths.append(r["path"])
                t = row_tags(r)
                for c in cols:
                    codes[c].append(self.vocab[c].setdefault(t.get(c, ""), len(self.vocab[c])))
        self.is_ms = np.array(src)
        self.codes = {c: np.array(v, dtype=np.int16) for c, v in codes.items()}
        # ligne de tags.tsv -> (source, split, morceau, début, longueur) ; tags.tsv = aria.tsv puis musescore.tsv
        n_aria = int((~self.is_ms).sum())
        self.loc = np.full((len(split), 4), -1, dtype=np.int64)  # split, chunk, off, len
        self.chunks = {}
        for s_i, sname in enumerate(("aria", "musescore")):
            for sp_i, sp in enumerate(("train", "val", "test")):
                ch = load_split(sname, sp)
                self.chunks[(sname, sp)] = ch
                for ci, (_, idx) in enumerate(ch):
                    rows = idx[:, 0] + (n_aria if sname == "musescore" else 0)
                    self.loc[rows] = np.stack([np.full(len(idx), sp_i), np.full(len(idx), ci), idx[:, 1], idx[:, 2]], 1)
        print(f"banque d'amorces : {(self.loc[:, 0] >= 0).sum()} morceaux en {time.time() - t0:.0f} s", flush=True)

    def pick(self, tags, secs, rng, tries=20):
        """Morceau qui porte le plus de tags demandés (au hasard parmi les meilleurs) ; renvoie (infos, ids)."""
        ok = (self.loc[:, 0] >= 0) & (self.loc[:, 3] > 600)
        score = np.zeros(len(ok), dtype=np.int16)
        asked = {c: v for c, v in tags.items() if c in self.cols}
        for c, v in asked.items():
            code = self.vocab[c].get(v)
            if code is not None:
                score += self.codes[c] == code
        score[~ok] = -1
        best = np.nonzero(score == score.max())[0]
        for row in rng.choice(best, min(tries, len(best)), replace=False):
            ids = self.prime_ids(int(row), secs)
            if ids is not None:
                sname = "musescore" if self.is_ms[row] else "aria"
                have = {c: k for c in self.cols for k, code in self.vocab[c].items() if code == self.codes[c][row] and k}
                return dict(fichier=Path(self.paths[row]).name, source=sname, tags=have,
                            communs=int(score[row]), demandes=len(asked)), ids
        raise gr.Error("Aucun morceau utilisable pour ces tags.")

    def prime_ids(self, row, secs):
        """Musique du début du morceau (après <S>), coupée avant le (secs/5)-ième <T> ; None si trop peu de notes."""
        sp, ci, off, ln = (int(x) for x in self.loc[row])
        sname = "musescore" if self.is_ms[row] else "aria"
        arr = self.chunks[(sname, ("train", "val", "test")[sp])][ci][0]
        if longest_time_run(self.chunks[(sname, ("train", "val", "test")[sp])], (ci, 0, off, ln)) > 20:
            return None  # fichier à silences géants
        raw = np.asarray(arr[off:off + ln]).tolist()
        music = raw[raw.index(T.tok_to_id["<S>"]) + 1:]
        cut = [i for i, t in enumerate(music) if t == T.tok_to_id["<T>"]]
        k = max(1, int(round(secs / 5)))
        if len(cut) < k:
            return None
        ids = [t for t in music[:cut[k - 1]] if t != T.tok_to_id["<D>"]]
        notes = sum(isinstance(T.id_to_tok[t], tuple) and T.id_to_tok[t][0] == "piano" for t in ids)
        return ids if notes >= 8 else None


class AriaGen:
    """aria-medium-base affiné avec les tags (runs/aria_tags2/final), identifiants Aria directs."""
    name = "aria-medium-base (Apache-2.0) affiné sur Aria-MIDI + MuseScore avec les tags"
    works = set()  # aucun effet net (outputs/eval_tags_aria, tag_loss_test) : utiliser l'amorce
    max_tokens, default_tokens = 8000, 2048

    def __init__(self, mdir):
        self.mdir = mdir
        self.model = AriaLM.load(mdir).eval()
        cfg = self.model.cfg
        self.tt = cfg["tag_tokens"]
        self.inv = {v: k for k, v in self.tt.items()}
        self.tags = cfg["tag_primary"] + cfg["tag_advanced"]  # ordre de l'entraînement
        self.allowed, self.eos, self.start = piano_generation_ids()
        for c, vals in CHOICES.items():  # chaque valeur proposée doit être un token connu
            for v in vals:
                assert model_tag(c, v) in self.tt, f"{model_tag(c, v)} absent du vocabulaire"
        self.stop = threading.Event()
        self.bank = PrimeBank(list(CHOICES))
        self.judge = Judge()
        self.cuts = json.loads((ROOT / "data/tags/thresholds.json").read_text())["seuils"]
        self.grid = rank_grid()

    def candidates(self, head, tags, n_cand, secs, temperature, top_p, seed, progress):
        """Recherche par étapes de 5 s : à chaque étape, n_cand suites de 5 s du début retenu, notées sur tout le
        début (mesures techniques + juge) ; on garde la meilleure. Renvoie (infos, début)."""
        rounds = max(1, int(round(secs / 5)))
        tt = T.tok_to_id["<T>"]
        measured = [c for c in MEASURED if tags.get(c)]
        judged = {c: v for c, v in tags.items() if c in self.judge.j["cols"]}
        prefix, history, b = [], [], None
        for r in range(rounds):
            cands = []
            for i in range(n_cand):
                if self.stop.is_set():
                    break
                progress((r * n_cand + i) / (rounds * n_cand), desc=f"étape {r + 1}/{rounds}, candidat {i + 1}/{n_cand}")
                torch.manual_seed(seed * 1000 + r * 100 + i)
                lps = []
                ext = self.model.generate(head + self.start + prefix, 300, self.allowed, {self.eos}, temperature,
                                          top_p, time_id=tt, stop_after=(tt, 2 if prefix else 1), lp_out=lps)
                ids = prefix + ext
                md = self.to_md(self.start + ids)
                if len(md.note_msgs) < 4 * (r + 1):
                    continue
                tmp = OUT / "_candidat.mid"
                md.to_midi().save(tmp)
                f = ef.facts_for(tmp)
                got = measure(f, self.cuts, self.grid) if "erreur" not in f else {}
                m = {}
                for c in measured:
                    want, have = tags[c], got.get(c)
                    lv = CHOICES[c] if c != "style" else None
                    m[c] = (1.0 if want == have else
                            0.5 if (lv and have and abs(lv.index(want) - lv.index(have)) == 1) else 0.0)
                cands.append(dict(ids=ids, mesures=m, juge=self.judge.probs(features(self.model, ids), judged),
                                  lp=float(np.mean(lps)) if lps else -9.0, rep=rep6(md),
                                  dur=float(f.get("duree_note_med_ms") or 0)))
            if not cands:
                if prefix:
                    break  # on garde le début de l'étape précédente
                raise gr.Error("Aucun début utilisable : réessayez avec une autre graine.")
            top = {c: max(x["juge"].get(c, 0) for x in cands) or 1 for c in judged}
            # cohérence : vraisemblance typique (proche de la médiane des candidats) ; la plus haute vraisemblance
            # désigne des boucles (essai du 04/12 : rep6 0,996), la plus basse des passages chaotiques
            lp_med = float(np.median([x["lp"] for x in cands]))
            for x in cands:  # mesures + juge (absolu et relatif aux candidats) + cohérence − boucles
                x["coherence"] = float(np.exp(-abs(x["lp"] - lp_med) / 0.25))
                x["score"] = (sum(x["mesures"].values())
                              + sum(0.5 * p + 0.5 * p / top[c] for c, p in x["juge"].items())
                              + W_COHERENCE * x["coherence"] - W_REPETITION * max(0.0, x["rep"] - REP_OK)
                              - W_SHORT * max(0.0, 1 - x["dur"] / SHORT_MS))
            b = max(cands, key=lambda x: x["score"])
            prefix = b["ids"]
            history.append(dict(etape=r + 1, score=round(b["score"], 2), coherence=round(b["coherence"], 2),
                                rep6=round(b["rep"], 2), note_ms=int(b["dur"]),
                                lp=round(b["lp"], 2), juge={c: round(p, 2) for c, p in b["juge"].items()}))
        info = dict(mode="juge", secondes=5 * len(history), candidats=n_cand, etapes=len(history),
                    score=round(b["score"], 2), score_max=len(measured) + len(b["juge"]) + W_COHERENCE,
                    mesures=b["mesures"], juge={c: round(p, 2) for c, p in b["juge"].items()}, historique=history)
        return info, prefix

    def run(self, tags, n_tokens, temperature, top_p, cfg, seed, progress, prime_secs=0, mode="juge", n_cand=8):
        head = [self.tt[model_tag(c, tags[c])] for c in self.tags if tags.get(c)]
        self.stop.clear()
        prime, self.prime_info, self.loop_info = [], None, None
        if mode == "juge" and prime_secs > 0:
            self.prime_info, prime = self.candidates(head, tags, n_cand, prime_secs, temperature, top_p, seed,
                                                     progress)
        elif mode == "amorce" and prime_secs > 0:
            self.prime_info, prime = self.bank.pick(tags, prime_secs, np.random.default_rng(seed))
            self.prime_info.update(mode="amorce", secondes=prime_secs)
        t0 = time.time()
        ids = self.continue_without_loops(head, prime, n_tokens, temperature, top_p, cfg, seed, progress)
        return self.start + prime + ids, len(ids), time.time() - t0, [self.inv[i] for i in head]

    def continue_without_loops(self, head, prime, n_tokens, temperature, top_p, cfg, seed, progress):
        """Suite par tranches de 10 s ; une tranche qui redit les 30 s précédentes (loop_rate > LOOP_MAX) ou qui
        finit le morceau avant la moitié des tokens demandés est régénérée avec une autre graine, jusqu'à
        LOOP_TRIES essais (on garde la meilleure)."""
        tt = T.tok_to_id["<T>"]
        music, out, tranches = list(prime), [], []
        while len(out) < n_tokens and not self.stop.is_set():
            t_start = 5000 * music.count(tt)  # le début ou la tranche précédente s'arrête juste avant un <T>
            best = None
            for k in range(LOOP_TRIES):
                torch.manual_seed(seed * 7919 + len(tranches) * 31 + k)
                done = len(out)

                def tick(n, done=done):
                    if (done + n) % 32 == 0:
                        progress(min((done + n) / n_tokens, 1), desc=f"{done + n} / {n_tokens} tokens")
                ext = self.model.generate(head + self.start + music, min(900, n_tokens - len(out)), self.allowed,
                                          {self.eos}, temperature, top_p,
                                          uncond_prompt=self.start + music if head else None, cfg_scale=cfg,
                                          should_stop=self.stop.is_set, on_token=tick, time_id=tt,
                                          stop_after=(tt, 3 if music else 2))
                why = self.model.last_stop
                if not ext:
                    best = best or (0.0, ext, why)
                    break
                lr = loop_rate(self.to_md(self.start + music + ext), t_start, t_start + 10_000)
                early = why == "fin" and len(out) + len(ext) < n_tokens // 2  # fin trop précoce (<E> avant la moitié)
                bad = lr + (1.0 if early else 0.0)
                if best is None or bad < best[0]:
                    best = (bad, ext, why)
                if (lr <= LOOP_MAX and not early) or why == "arrêt":
                    break
            lr, ext, why = best
            tranches.append(dict(boucle=round(lr % 1.0 if lr >= 1 else lr, 2), essais=k + 1))
            music += ext
            out += ext
            if why in ("fin", "arrêt") or not ext:  # « max » : tranche très dense coupée à 900 tokens, on continue
                break
        self.loop_info = dict(tranches=len(tranches), regenerees=sum(t["essais"] > 1 for t in tranches),
                              boucle_max=max((t["boucle"] for t in tranches), default=0.0))
        return out

    def to_md(self, ids):
        seq = T.decode([int(i) for i in ids])
        return T.detokenize(seq if seq[-1] == "<E>" else seq + ["<E>"])


# --------------------------------------------------------------------------- rendu
def synth(md, sr=22050):
    """Piano approximatif : partiels harmoniques à décroissance exponentielle (pédale intégrée aux durées)."""
    md.resolve_pedal()
    notes = [(md.tick_to_ms(n["data"]["start"]) / 1000, md.tick_to_ms(n["data"]["end"]) / 1000,
              n["data"]["pitch"], n["data"]["velocity"]) for n in md.note_msgs]
    if not notes:
        return sr, np.zeros(sr, np.int16)
    t0 = min(n[0] for n in notes)
    total = max(n[1] for n in notes) - t0 + 1.0
    out = np.zeros(int(total * sr) + sr, np.float32)
    for s, e, p, v in notes:
        dur = min(max(e - s, 0.05), 6.0)
        n = int((dur + 0.35) * sr)
        t = np.arange(n, dtype=np.float32) / sr
        f = 440.0 * 2 ** ((p - 69) / 12)
        tau = 0.4 + 2.6 * (1 - (p - 21) / 87)  # les graves résonnent plus longtemps
        x = np.zeros(n, np.float32)
        for k in range(1, 7):
            if k * f > sr * 0.45:
                break
            x += np.sin(2 * np.pi * k * f * t) * np.exp(-t * k ** 0.7 / tau) / k ** 1.4
        x *= np.minimum(t / 0.004, 1.0)  # attaque
        rel = t > dur
        x[rel] *= np.exp(-(t[rel] - dur) / 0.07)  # relâchement
        i = int((s - t0 + 0.05) * sr)
        out[i:i + n] += x * (v / 127) ** 1.6
    out /= max(np.percentile(np.abs(out), 99.9), 1e-6) * 1.4
    return sr, (np.tanh(out) * 32000).astype(np.int16)


def piano_roll(md, width=960, height=300, mark_s=None):
    notes = [(md.tick_to_ms(n["data"]["start"]) / 1000, md.tick_to_ms(n["data"]["end"]) / 1000,
              n["data"]["pitch"], n["data"]["velocity"]) for n in md.note_msgs]
    if not notes:
        return "<p>Aucune note.</p>"
    t0, t1 = min(n[0] for n in notes), max(n[1] for n in notes)
    lo, hi = min(n[2] for n in notes) - 2, max(n[2] for n in notes) + 2
    sx, sy = width / max(t1 - t0, 1e-3), height / (hi - lo + 1)
    rects = [f'<rect x="{(s - t0) * sx:.1f}" y="{(hi - p) * sy:.1f}" width="{max((e - s) * sx, 1.5):.1f}" '
             f'height="{max(sy - 0.5, 1):.1f}" fill="#4f6bed" fill-opacity="{0.3 + 0.7 * v / 127:.2f}"/>'
             for s, e, p, v in notes[:6000]]
    # repères des do (C)
    lines = [f'<line x1="0" x2="{width}" y1="{(hi - p) * sy + sy:.1f}" y2="{(hi - p) * sy + sy:.1f}" '
             f'stroke="#888" stroke-opacity="0.25"/><text x="2" y="{(hi - p) * sy + sy - 2:.1f}" font-size="9" '
             f'fill="#888">C{p // 12 - 1}</text>' for p in range(lo, hi + 1) if p % 12 == 0]
    secs = [f'<line y1="0" y2="{height}" x1="{k * sx:.1f}" x2="{k * sx:.1f}" stroke="#888" stroke-opacity="0.15"/>'
            for k in range(0, int(t1 - t0) + 1, 5)]
    if mark_s is not None:  # fin de l'amorce
        x = (mark_s - t0) * sx
        secs.append(f'<rect x="0" y="0" width="{max(x, 0):.1f}" height="{height}" fill="#e5484d" fill-opacity="0.07"/>'
                    f'<line y1="0" y2="{height}" x1="{x:.1f}" x2="{x:.1f}" stroke="#e5484d" stroke-width="2"/>')
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:rgba(127,127,127,0.06);'
            f'border-radius:6px">{"".join(secs + lines + rects)}</svg>'
            f'<div style="font-size:12px;opacity:.7">{t1 - t0:.0f} s, {len(notes)} notes, lignes verticales toutes les 5 s</div>')


# --------------------------------------------------------------------------- application
def build(gen, combos):
    cuts = json.loads((ROOT / "data/tags/thresholds.json").read_text())["seuils"]
    grid = rank_grid()
    OUT.mkdir(parents=True, exist_ok=True)
    tag_keys = [k for k in MAIN_UI + ADV_UI if k in gen.tags]
    main_ui = [k for k in MAIN_UI if k in gen.tags]
    adv_ui = [k for k in ADV_UI if k in gen.tags]

    def label(c):
        return LABELS[c] + (" ✓" if c in gen.works else "")

    def generate(*args, progress=gr.Progress()):
        vals = dict(zip(tag_keys, args[:len(tag_keys)]))
        n_tokens, temperature, top_p, cfg, seed, mode_lbl, prime_secs, n_cand = args[len(tag_keys):]
        mode = MODES.get(mode_lbl, "libre")
        tags = {k: v for k, v in vals.items() if v and v != NONE}
        seed = random.randrange(1_000_000) if seed is None or seed < 0 else int(seed)
        ids, n_new, dt, head = gen.run(tags, int(n_tokens), temperature, top_p, cfg, seed, progress,
                                       int(prime_secs or 0), mode, int(n_cand or 8))
        pinfo, linfo = gen.prime_info, gen.loop_info
        stamp = time.strftime("%Y%m%d-%H%M%S")
        f_mid = OUT / f"{stamp}_seed{seed}.mid"
        try:
            md = gen.to_md(ids)
            md.to_midi().save(f_mid)
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"MIDI invalide ({type(e).__name__}: {e}). Essayez une autre graine.")
        facts = ef.facts_for(f_mid)
        got = measure(facts, cuts, grid) if "erreur" not in facts else {}
        rows = []
        for c in MEASURED + ["key", "mode"]:
            want, have = tags.get(c, ""), got.get(c, "")
            mark = ""
            if want and have:
                lv = CHOICES[c] if c in ("speed", "dynamics", "polyphony", "register") else None
                mark = ("✓" if want == have else
                        "≈" if lv and abs(lv.index(want) - lv.index(have)) == 1 else "✗")
            rows.append([LABELS[c], want or ("(libre)" if c in tag_keys else "(non réglable)"), have or "?", mark])
        audio = synth(md)
        prime_txt = ""
        if pinfo and pinfo["mode"] == "juge":
            ms = ", ".join(f"{k} {'✓' if v == 1 else '≈' if v else '✗'}" for k, v in pinfo["mesures"].items())
            jg = ", ".join(f"{k} {v:.2f}" for k, v in pinfo["juge"].items())
            steps = " → ".join(str(h["score"]) for h in pinfo["historique"])
            prime_txt = (f"\n\n**Début généré** ({pinfo['secondes']} s, en rouge) : {pinfo['etapes']} étape(s) de 5 s, "
                         f"{pinfo['candidats']} candidats par étape ; score {pinfo['score']} / {pinfo['score_max']} "
                         f"(par étape : {steps}). Mesures : {ms or '—'} · juge (probabilité) : {jg or '—'} · "
                         f"vraisemblance par étape (log-prob. moyenne) : "
                         f"{' → '.join(str(h['lp']) for h in pinfo['historique'])} · redites (rep6) : "
                         f"{' → '.join(str(h['rep6']) for h in pinfo['historique'])}")
        elif pinfo:
            tg = ", ".join(f"{k}={v}" for k, v in pinfo["tags"].items())
            prime_txt = (f"\n\n**Amorce** ({pinfo['secondes']} s, en rouge) : `{pinfo['fichier']}` ({pinfo['source']}), "
                         f"{pinfo['communs']} tag(s) en commun sur {pinfo['demandes']} demandés. Ses tags : {tg or '—'}")
        info = (f"**Graine {seed}** · {n_new} tokens en {dt:.0f} s ({n_new / max(dt, 1e-3):.0f} tokens/s) · "
                f"{facts.get('notes', 0)} notes, {facts.get('duree_s', 0):.0f} s"
                + (" · arrêté à la main" if gen.stop.is_set() else "")
                + f"\n\nEn-tête envoyé au modèle : `{' '.join(head) or '(aucun tag)'}`" + prime_txt
                + (f"\n\n**Contrôle des boucles** : {linfo['tranches']} tranches de 10 s, {linfo['regenerees']} "
                   f"régénérée(s), redite max. {linfo['boucle_max']}" if linfo else ""))
        rec = dict(fichier=f_mid.name, modele=str(gen.mdir.relative_to(ROOT)), tags=tags, graine=seed, tokens=n_new, temperature=temperature, top_p=top_p,
                   guidage=cfg, amorce=pinfo, boucles=linfo, mesure=got, notes=facts.get("notes"), duree_s=facts.get("duree_s"))
        with open(OUT / "history.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return audio, str(f_mid), piano_roll(md, mark_s=pinfo["secondes"] if pinfo else None), rows, info, f_mid.name, gr.update(value=None), ""

    def rate(last, score, comment):
        if not last:
            raise gr.Error("Générez d'abord un morceau.")
        if not score:
            raise gr.Error("Choisissez une note de 1 à 5.")
        with open(OUT / "ratings.jsonl", "a") as f:
            f.write(json.dumps(dict(fichier=last, note=int(score), commentaire=comment,
                                    date=time.strftime("%F %T")), ensure_ascii=False) + "\n")
        gr.Info(f"Note {score}/5 enregistrée pour {last}")

    def preset(name):
        p = PRESETS.get(name, {})
        return [p.get(k, NONE) for k in tag_keys]

    def randomize():
        r = random.choice(combos)
        return [r.get(k) or NONE for k in tag_keys]

    with gr.Blocks(title="Piano LLM : tags → MIDI") as app:
        gr.Markdown(
            "# Piano LLM : tags → MIDI\n"
            f"Modèle : `{gen.mdir.relative_to(ROOT)}` ({gen.name}). "
            "Les tags marqués ✓ ont un effet mesuré ; les autres orientent "
            "le modèle sans garantie. « — » laisse le modèle libre.")
        with gr.Row():
            with gr.Column(scale=5):
                with gr.Row():
                    pre = gr.Dropdown([NONE] + list(PRESETS), value=NONE, label="Préréglage", scale=3)
                    rnd = gr.Button("🎲 Tags au hasard", scale=1)
                    clr = gr.Button("Tout effacer", scale=1)
                boxes = {}
                for i in range(0, len(main_ui), 5):
                    with gr.Row():
                        for c in main_ui[i:i + 5]:
                            boxes[c] = gr.Dropdown([NONE] + CHOICES[c], value=NONE, label=label(c),
                                                   min_width=120)
                with gr.Accordion("Tags avancés (effet faible ou nul pour l'instant)", open=False):
                    with gr.Row():
                        for c in adv_ui:
                            boxes[c] = gr.Dropdown([NONE] + CHOICES[c], value=NONE, label=label(c),
                                                   min_width=100)
                has_prime = isinstance(gen, AriaGen)
                with gr.Row(visible=has_prime):
                    mode_r = gr.Radio(list(MODES), value=list(MODES)[0], label="Début du morceau",
                                      info="le style suit le début : c'est lui qui porte vos tags")
                    prime = gr.Slider(5, 30, value=15, step=5, label="Durée du début (s)",
                                      info="généré + juge : une étape de recherche par tranche de 5 s")
                    n_cand = gr.Slider(2, 16, value=8, step=1, label="Candidats par étape (généré + juge)",
                                       info="≈ 1 s par candidat et par étape")
                with gr.Accordion("Réglages de génération", open=False):
                    with gr.Row():
                        n_tok = gr.Slider(256, gen.max_tokens, value=gen.default_tokens, step=64,
                                          label="Tokens max (≈ 3 par note)",
                                          info="2 048 ≈ 40 s à 2 min de musique")
                        temp = gr.Slider(0.6, 1.3, value=1.0, step=0.05, label="Température",
                                         info="plus bas = plus sage et répétitif")
                    with gr.Row():
                        top_p = gr.Slider(0.8, 1.0, value=0.95, step=0.01, label="top-p")
                        cfg = gr.Slider(1.0, 3.0, value=1.0, step=0.5, label="Guidage (γ)",
                                        info="1 = aucun ; 2 renforce un peu les tags, 2× plus lent")
                        seed = gr.Number(value=-1, precision=0, label="Graine (-1 = au hasard)")
                with gr.Row():
                    go = gr.Button("🎹 Générer", variant="primary", scale=3)
                    stop = gr.Button("⏹ Arrêter", scale=1)
            with gr.Column(scale=4):
                audio = gr.Audio(label="Écoute (synthèse simple ; le MIDI sonnera mieux dans un vrai lecteur)",
                                 type="numpy", interactive=False)
                midi = gr.File(label="MIDI")
                info = gr.Markdown()
                table = gr.Dataframe(headers=["Tag", "Demandé", "Obtenu", ""],
                                     label="Demandé / obtenu (tags mesurables ; ≈ = à un niveau près)",
                                     interactive=False, wrap=True)
                last = gr.State("")
                with gr.Group():
                    score = gr.Radio(["1", "2", "3", "4", "5"], label="Votre note (enregistrée dans outputs/app/ratings.jsonl)")
                    comment = gr.Textbox(label="Commentaire", lines=1, placeholder="ex. : bonne mélodie, fin abrupte…")
                    save = gr.Button("Enregistrer la note")
        roll = gr.HTML()

        tag_boxes = [boxes[k] for k in tag_keys]
        go.click(generate, tag_boxes + [n_tok, temp, top_p, cfg, seed, mode_r, prime, n_cand],
                 [audio, midi, roll, table, info, last, score, comment], show_progress_on=[audio])
        stop.click(lambda: gen.stop.set(), None, None, queue=False)
        pre.change(preset, pre, tag_boxes)
        rnd.click(randomize, None, tag_boxes)
        clr.click(lambda: [NONE] * len(tag_keys), None, tag_boxes)
        save.click(rate, [last, score, comment], None)
    return app


def load_combos(n=20_000, seed=0):
    """Combinaisons réelles de tags principaux (≥ 3 tags), pour « Tags au hasard »."""
    rows = []
    with open(ROOT / "data/tags/tags.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            t = {k: v for k, v in row_tags(r).items() if k in MAIN_UI and v in CHOICES[k]}
            if sum(k in t for k in ("genre", "period", "form", "difficulty")) >= 2:
                rows.append(t)
    random.Random(seed).shuffle(rows)
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/aria_tags2/final")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    mdir = ROOT / a.model
    is_aria = "tag_tokens" in json.loads((mdir / "config.json").read_text())
    gen = (AriaGen if is_aria else Gen)(mdir)
    app = build(gen, load_combos())
    app.queue(default_concurrency_limit=1).launch(server_name=a.host, server_port=a.port,
                                                  theme=gr.themes.Soft(), show_error=True)


if __name__ == "__main__":
    main()
