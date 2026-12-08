"""Juge des débuts de morceaux : prédit les tags subjectifs (genre, period, form, media, region, difficulty)
à partir des états internes d'Aria sur les ~10 premières secondes.

Pourquoi : le modèle Aria ignore ses tokens de tags (scripts/tag_loss_test.py). Dans l'interface, il génère
plusieurs débuts, ce juge (avec les mesures techniques d'eval_tags) choisit celui qui porte le mieux les tags
demandés, et le modèle continue à partir de ce début.

Caractéristiques : moyenne, sur les tokens de musique, des états cachés (couche du milieu et sortie finale)
du modèle, avec pour entrée [piano, <S>] + musique (sans en-tête de tags). Classifieurs : régression
logistique multinomiale (torch, L2), une par colonne, entraînée sur de vrais débuts (train), mesurée sur val.

  venv/bin/python scripts/judge.py extract   # états de ~20 000 débuts → data/judge/feats_*.pt
  venv/bin/python scripts/judge.py train     # classifieurs → models/judge/judge.pt + précision sur val
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from add_tag_tokens_aria import tag_value  # noqa: E402
from aria_model import AriaLM  # noqa: E402

JUDGE_COLS = ["genre", "period", "form", "media", "region", "difficulty"]  # colonnes extraites de tags.tsv

# Tags réduits (04/12, choix de l'utilisateur) : valeurs bien reconnues et assez fréquentes, doublons fusionnés.
# genre fusionne genre + media ; film = soundtrack hors anime / jeu vidéo, ou media film_tv.
REDUCED = {
    "genre": ["classical", "pop", "jazz", "ragtime", "film"],
    "period": ["baroque", "classical", "romantic", "modern"],
    "form": ["sonata", "etude", "waltz", "fugue", "canon", "mazurka"],
    "difficulty": ["beginner", "intermediate", "advanced"],
}
FORM_MAP = {"sonatina": "sonata", "prelude_and_fugue": "fugue"}
# valeur réduite -> token de tag du modèle (en-tête ; le modèle Aria l'ignore en pratique)
TO_MODEL = {("genre", "film"): ("genre", "soundtrack"), ("period", "modern"): ("period", "modern")}


def reduce_tags(r):
    """Ligne de tags.tsv (valeurs brutes) -> tags réduits ({} pour ce qui sort de la liste)."""
    g, m = r.get("genre", ""), r.get("media", "")
    out = {}
    if g in ("classical", "pop", "jazz", "ragtime"):
        out["genre"] = g
    elif m == "film_tv" or (g == "soundtrack" and m not in ("anime", "video_game")):
        out["genre"] = "film"
    p = {"contemporary": "modern"}.get(r.get("period", ""), r.get("period", ""))
    if p in REDUCED["period"]:
        out["period"] = p
    f = FORM_MAP.get(tag_value("form", r.get("form", "")), tag_value("form", r.get("form", "")))
    if f in REDUCED["form"]:
        out["form"] = f
    if r.get("difficulty") in REDUCED["difficulty"]:
        out["difficulty"] = r["difficulty"]
    return out
MID_LAYER = 8
SECS = 10


def tok_ids():
    from ariautils.tokenizer import AbsTokenizer
    t = AbsTokenizer()
    return t, t.tok_to_id[("prefix", "instrument", "piano")], t.tok_to_id["<S>"], t.tok_to_id["<T>"], t.tok_to_id["<D>"]


T, PIANO, S, TT, D = tok_ids()


def opening(music, secs=SECS):
    """Début de la musique (tokens après <S>) jusqu'au (secs/5)-ième <T> exclu, sans <D> ; None si trop court."""
    k = max(1, int(round(secs / 5)))
    cut = [i for i, t in enumerate(music) if t == TT]
    if len(cut) < k:
        return None
    return [int(t) for t in music[:cut[k - 1]] if t != D]


def n_notes(ids):
    return sum(isinstance(T.id_to_tok[t], tuple) and T.id_to_tok[t][0] == "piano" for t in ids)


@torch.no_grad()
def features(model, music):
    """Moyenne des états (couche MID_LAYER et sortie finale) sur les tokens de musique → vecteur float32 (2 d)."""
    ids = torch.as_tensor([[PIANO, S] + list(music)], device=model.lm_head.weight.device)
    x = model.model.tok_embeddings(ids)
    if model.tag_scale != 1.0:
        x = torch.where((ids >= model.tag_start)[..., None], x * model.tag_scale, x)
    cos, sin = model.cos[:ids.shape[1]], model.sin[:ids.shape[1]]
    mid = None
    for i, blk in enumerate(model.model.encode_layers):
        x = blk(x, cos, sin)
        if i == MID_LAYER - 1:
            mid = x
    out = model.model.out_layer_norm(x)
    return torch.cat([mid[0, 2:].float().mean(0), out[0, 2:].float().mean(0)]).cpu()


# --------------------------------------------------------------------------- extraction
def extract(a):
    from tokenize_dataset import load_split
    from train_aria import longest_time_run
    rng = np.random.default_rng(0)
    model = AriaLM.load(ROOT / a.model).eval()
    labels = {s: list(csv.DictReader(open(ROOT / "data/tags/tags.tsv"), delimiter="\t")) for s in ("all",)}["all"]
    n_aria = sum(r["source"] == "aria" for r in labels)
    out_dir = ROOT / "data/judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("val", "train"):
        rows = []
        for src, n_max in (("musescore", None), ("aria", a.n_aria if sp == "train" else None)):
            ch = load_split(src, sp)
            docs = [(ci, int(r), int(o), int(ln)) for ci, (_, idx) in enumerate(ch) for r, o, ln in idx]
            if n_max and len(docs) > n_max:
                docs = [docs[i] for i in rng.choice(len(docs), n_max, replace=False)]
            for ci, r, o, ln in docs:
                if src == "musescore" and longest_time_run(ch, (ci, r, o, ln)) > 20:
                    continue
                raw = np.asarray(ch[ci][0][o:o + min(ln, 4000)]).tolist()
                if S not in raw:
                    continue
                op = opening(raw[raw.index(S) + 1:])
                if op is None or n_notes(op) < 8:
                    continue
                rows.append((src, r + (n_aria if src == "musescore" else 0), op))
        t0 = time.time()
        feats = torch.stack([features(model, op) for _, _, op in rows]).half()
        lab = {c: [tag_value(c, labels[g][c]) if labels[g][c] else "" for _, g, _ in rows] for c in JUDGE_COLS}
        torch.save({"feats": feats, "labels": lab, "source": [s for s, _, _ in rows], "row": [g for _, g, _ in rows]},
                   out_dir / f"feats_{sp}.pt")
        print(f"{sp} : {len(rows)} débuts, {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------- classifieurs
def fit(X, y, n_cls, wd, iters=300):
    W = torch.zeros(X.shape[1], n_cls, requires_grad=True, device=X.device)
    b = torch.zeros(n_cls, requires_grad=True, device=X.device)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + wd * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def train(a):
    d = ROOT / "data/judge"
    tr, va = torch.load(d / "feats_train.pt"), torch.load(d / "feats_val.pt")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Xva = tr["feats"].float().to(dev), va["feats"].float().to(dev)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    judge = {"mean": mu.cpu(), "std": sd.cpu(), "mid_layer": MID_LAYER, "secs": SECS, "model": a.model, "cols": {}}
    report = {}

    def reduced(lab):
        n = len(lab["genre"])
        rr = [reduce_tags({c: lab[c][i] for c in JUDGE_COLS}) for i in range(n)]
        return {c: [x.get(c, "") for x in rr] for c in REDUCED}
    ltr, lva = reduced(tr["labels"]), reduced(va["labels"])
    for c in REDUCED:
        ytr, yva = ltr[c], lva[c]
        vals, cnt = np.unique([v for v in ytr if v], return_counts=True)
        classes = [str(v) for v, k in zip(vals, cnt) if k >= a.min_count]
        ci = {v: i for i, v in enumerate(classes)}
        itr = [i for i, v in enumerate(ytr) if v in ci]
        iva = [i for i, v in enumerate(yva) if v in ci]
        Ytr = torch.tensor([ci[ytr[i]] for i in itr], device=dev)
        Yva = torch.tensor([ci[yva[i]] for i in iva], device=dev)
        best = None
        for wd in (1e-4, 1e-3, 1e-2):  # choix de la régularisation sur val
            W, b = fit(Xtr[itr], Ytr, len(classes), wd)
            pred = (Xva[iva] @ W + b).argmax(-1)
            acc = (pred == Yva).float().mean().item()
            per = [((pred == Yva) & (Yva == k)).sum().item() / max((Yva == k).sum().item(), 1)
                   for k in range(len(classes)) if (Yva == k).any()]
            bal = float(np.mean(per))
            if best is None or bal > best[0]:
                best = (bal, acc, wd, W, b)
        bal, acc, wd, W, b = best
        maj = Yva.bincount(minlength=len(classes)).max().item() / len(iva)
        judge["cols"][c] = {"classes": classes, "W": W.cpu(), "b": b.cpu()}
        rec = {v: round(float(((Xva[iva] @ W + b).argmax(-1)[Yva == k] == k).float().mean()), 2)
               for k, v in enumerate(classes) if (Yva == k).any()}
        report[c] = {"rappel": rec, "classes": len(classes), "n_train": len(itr), "n_val": len(iva), "precision": round(acc, 3),
                     "precision_equilibree": round(bal, 3), "majoritaire": round(maj, 3), "hasard_equilibre":
                     round(1 / max(int(Yva.unique().numel()), 1), 3), "wd": wd}
        print(c, report[c], flush=True)
    out = ROOT / "models/judge"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(judge, out / "judge.pt")
    (out / "rapport.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


class Judge:
    """Probabilité des tags subjectifs demandés pour un début (liste de tokens de musique)."""

    def __init__(self, path=ROOT / "models/judge/judge.pt"):
        self.j = torch.load(path, weights_only=False)  # fichier produit par judge.py train

    def probs(self, feat, tags):
        x = (feat.float() - self.j["mean"]) / self.j["std"]
        out = {}
        for c, v in tags.items():
            m = self.j["cols"].get(c)
            v = tag_value(c, v)
            if m is None or v not in m["classes"]:
                continue
            p = F.softmax(x @ m["W"] + m["b"], -1)
            out[c] = float(p[m["classes"].index(v)])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["extract", "train"])
    ap.add_argument("--model", default="runs/aria_tags2/final")
    ap.add_argument("--n-aria", type=int, default=18000)
    ap.add_argument("--min-count", type=int, default=30)
    a = ap.parse_args()
    extract(a) if a.action == "extract" else train(a)


if __name__ == "__main__":
    main()
