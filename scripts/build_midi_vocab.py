"""Élargit le vocabulaire de Qwen3.5 avec les tokens MIDI (étape 5 du plan).

Ajoute à Qwen :
- les tokens AbsTokenizer utiles au piano seul : spéciaux (<S>, <E>, <D>, <T>…),
  préfixe instrument piano, notes piano (hauteur x vélocité), débuts, durées ;
- <midi> et </midi> pour encadrer la musique dans du texte ;
- des tokens de conditionnement tirés des métadonnées Aria : genre, époque,
  forme, difficulté, et compositeurs fréquents (>= --min-composer fichiers
  d'entraînement).

Les nouveaux embeddings (partagés avec la tête de sortie) sont initialisés à
la moyenne des anciens plus un petit bruit. La table abs_to_qwen.npy convertit
les identifiants stockés dans data/tokens (AbsTokenizer) en identifiants Qwen
(-1 pour un token AbsTokenizer non retenu).

Sortie : models/qwen35-midi-init/ (modèle texte seul, tokenizer, midi_vocab.json, abs_to_qwen.npy)
Usage : venv/bin/python scripts/build_midi_vocab.py
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from ariautils.tokenizer import AbsTokenizer
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

COND_FIELDS = ["genre", "music_period", "form", "difficulty"]
COND_NAMES = {"music_period": "period"}


def abs_token_name(t):
    """Nom lisible d'un token AbsTokenizer, ou None s'il n'est pas retenu."""
    if isinstance(t, str):  # <S>, <E>, <P>, <U>, <D>, <T>
        return f"<m:{t.strip('<>')}>"
    kind = t[0]
    if kind == "piano":
        return f"<m:p{t[1]}v{t[2]}>"
    if kind == "onset":
        return f"<m:o{t[1]}>"
    if kind == "dur":
        return f"<m:d{t[1]}>"
    if t == ("prefix", "instrument", "piano"):
        return "<m:piano>"
    return None


def slug(s: str) -> str:
    return re.sub(r"\s+", "_", s.strip().lower())


def cond_tokens(min_composer: int):
    with open(ROOT / "data/splits/aria.tsv") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["split"] == "train"]
    toks = []
    for field in COND_FIELDS:
        vals = sorted({r[field] for r in rows if r[field]})
        toks += [f"<c:{COND_NAMES.get(field, field)}={slug(v)}>" for v in vals]
    comp = Counter(r["composer"] for r in rows if r["composer"])
    toks += [f"<c:composer={slug(c)}>" for c, n in sorted(comp.items()) if n >= min_composer]
    toks.append("<c:composer=other>")
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/Qwen3.5-0.8B-Base")
    ap.add_argument("--out", default="models/qwen35-midi-init")
    ap.add_argument("--min-composer", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.1,
                    help="écart-type du bruit, en fraction de l'écart-type des anciens embeddings")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base, out = ROOT / a.base, ROOT / a.out

    # 1. Liste des nouveaux tokens
    T = AbsTokenizer()
    abs_names = {}
    for tok, i in T.tok_to_id.items():
        n = abs_token_name(tok)
        if n is not None:
            abs_names[i] = n
    midi_tokens = [abs_names[i] for i in sorted(abs_names)]
    wrap_tokens = ["<midi>", "</midi>"]
    conds = cond_tokens(a.min_composer)
    new_tokens = midi_tokens + wrap_tokens + conds
    assert len(set(new_tokens)) == len(new_tokens), "noms en double"
    print(f"Nouveaux tokens : {len(midi_tokens)} MIDI + {len(wrap_tokens)} balises "
          f"+ {len(conds)} conditionnement = {len(new_tokens)}")

    # 2. Tokenizer
    tok = AutoTokenizer.from_pretrained(base)
    n_old = len(tok)
    vocab = tok.get_vocab()  # coûteux : un seul appel
    clash = [t for t in new_tokens if t in vocab]
    assert not clash, f"déjà dans le vocabulaire Qwen : {clash[:5]}"
    tok.add_tokens([AddedToken(t, single_word=False, normalized=False) for t in new_tokens])
    ids = tok.convert_tokens_to_ids(new_tokens)
    assert ids == list(range(n_old, n_old + len(new_tokens))), "identifiants non contigus"

    # 3. Modèle : redimensionnement + initialisation
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    emb = model.get_input_embeddings()
    old = emb.weight.data[:n_old].clone()
    model.resize_token_embeddings(len(tok), pad_to_multiple_of=128, mean_resizing=False)
    emb = model.get_input_embeddings()
    g = torch.Generator().manual_seed(a.seed)
    mean, std = old.mean(0), old.std(0)
    n_rows = emb.weight.shape[0]
    with torch.no_grad():
        # nouveaux tokens + lignes de remplissage au-delà de len(tok)
        noise = torch.randn(n_rows - n_old, old.shape[1], generator=g) * std * a.noise
        emb.weight[n_old:] = mean + noise
    assert model.lm_head.weight.data_ptr() == emb.weight.data_ptr(), "embeddings non liés"
    model.config.use_cache = True
    print(f"Embeddings : {n_old} -> {n_rows} lignes ({len(tok)} tokens)")

    # 4. Sauvegarde
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    abs_to_qwen = np.full(T.vocab_size, -1, dtype=np.int32)
    for i, n in abs_names.items():
        abs_to_qwen[i] = tok.convert_tokens_to_ids(n)
    np.save(out / "abs_to_qwen.npy", abs_to_qwen)
    (out / "midi_vocab.json").write_text(json.dumps({
        "base_model": a.base,
        "qwen_vocab_before": n_old,
        "first_new_id": n_old,
        "embedding_rows": n_rows,
        "midi_tokens": midi_tokens,
        "wrap_tokens": wrap_tokens,
        "cond_tokens": conds,
        "min_composer": a.min_composer,
        "init": f"moyenne + bruit {a.noise} x std, graine {a.seed}",
    }, indent=1, ensure_ascii=False))
    print("Écrit dans", out)


if __name__ == "__main__":
    main()
