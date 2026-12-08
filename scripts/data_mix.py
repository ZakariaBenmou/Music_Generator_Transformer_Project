"""Mélange MIDI + texte et empaquetage en séquences de longueur fixe.

Format d'un document musical (identifiants Qwen) :
    [<c:genre=…> <c:period=…> <c:form=…> <c:difficulty=…> <c:composer=…>] <midi> tokens MIDI </midi> <|endoftext|>
Chaque champ de conditionnement connu est gardé avec la probabilité cond_keep,
pour que le modèle sache aussi générer sans conditionnement.

Un document texte : tokens Qwen + <|endoftext|> (déjà stocké ainsi).

PackedStream concatène les documents dans un ordre aléatoire (graine + époque)
et découpe le flux en séquences de seq_len tokens. Le texte est inséré pour
atteindre la proportion text_ratio des tokens. Tout est déterministe : la
reprise rejoue le flux et saute les séquences déjà vues.
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from tokenize_dataset import load_split  # noqa: E402

COND_FIELDS = [("genre", "genre"), ("music_period", "period"), ("form", "form"),
               ("difficulty", "difficulty"), ("composer", "composer")]
# Tags de data/tags/tags.tsv (build_tags.py), dans l'ordre où ils sont écrits dans l'en-tête.
# Les principaux sont ceux qu'un utilisateur non musicien donnera ; les avancés sont gardés
# moins souvent pour que le modèle compose bien sans eux.
PRIMARY_TAGS = ["genre", "period", "form", "media", "region", "difficulty", "speed", "dynamics", "length"]
ADVANCED_TAGS = ["polyphony", "register", "complexity", "key", "mode", "style"]


def _slug(s: str) -> str:
    return re.sub(r"\s+", "_", s.strip().lower())


class DocSource:
    """Documents d'un split, convertis à la volée en identifiants Qwen."""

    def __init__(self, chunks, kind, tok=None, abs_to_qwen=None, meta_rows=None, cond_keep=0.5,
                 tag_rows=None, tag_keep=(0.6, 0.3)):
        """tag_rows : tableau [lignes du TSV de split, tags] venant de load_tags ; si donné,
        l'en-tête est fait de ces tags (principaux gardés avec tag_keep[0], avancés avec
        tag_keep[1]) et meta_rows / cond_keep sont ignorés."""
        self.tags, self.tag_keep = tag_rows, tag_keep
        self.chunks = chunks
        self.kind = kind  # "midi" ou "text"
        # colonnes : morceau, ligne TSV, début, longueur
        self.docs = np.concatenate([
            np.concatenate([np.full((len(idx), 1), ci), idx], 1)
            for ci, (_, idx) in enumerate(chunks)
        ]) if chunks else np.zeros((0, 4), np.int64)
        self.abs_to_qwen = None if abs_to_qwen is None else abs_to_qwen.astype(np.int64)
        self.cond_keep = cond_keep
        if kind == "midi":
            v = tok.get_vocab()
            self.midi_open, self.midi_close = v["<midi>"], v["</midi>"]
            self.eos = tok.eos_token_id
            self.cond_ids = {k: i for k, i in v.items() if k.startswith("<c:")}
            self.meta = meta_rows  # liste de dict par ligne TSV, ou None

    def __len__(self):
        return len(self.docs)

    def n_tokens(self):
        return int(self.docs[:, 3].sum())

    def header(self, row, rng):
        if self.tags is not None:
            out, n_primary = [], len(PRIMARY_TAGS)
            for j, i in enumerate(self.tags[row]):
                keep = self.tag_keep[0] if j < n_primary else self.tag_keep[1]
                if i >= 0 and rng.random() < keep:
                    out.append(int(i))
            return out
        if self.meta is None:
            return []
        m = self.meta[row]
        out = []
        for field, name in COND_FIELDS:
            val = m.get(field)
            if not val or rng.random() >= self.cond_keep:
                continue
            key = f"<c:{name}={_slug(val)}>"
            if key not in self.cond_ids and name == "composer":
                key = "<c:composer=other>"
            if key in self.cond_ids:
                out.append(self.cond_ids[key])
        return out

    def get(self, i, rng):
        ci, row, off, ln = (int(x) for x in self.docs[i])
        raw = np.asarray(self.chunks[ci][0][off:off + ln], dtype=np.int64)
        if self.kind == "text":
            return raw
        q = self.abs_to_qwen[raw]
        assert (q >= 0).all(), "token MIDI non couvert par abs_to_qwen"
        return np.concatenate([self.header(row, rng), [self.midi_open], q,
                               [self.midi_close, self.eos]]).astype(np.int64)


def load_meta(tsv: Path):
    keep = [f for f, _ in COND_FIELDS]
    with open(tsv) as f:
        return [{k: r.get(k, "") for k in keep} for r in csv.DictReader(f, delimiter="\t")]


def load_tags(tsv: Path, tok):
    """tags.tsv -> {source: tableau int32 [lignes, PRIMARY_TAGS + ADVANCED_TAGS]} d'identifiants
    de tokens (-1 = tag inconnu), dans l'ordre des TSV de split (vérifié). Tableau compact :
    des dict par ligne prendraient plus d'1 Go par processus."""
    v = tok.get_vocab()
    cols = PRIMARY_TAGS + ADVANCED_TAGS
    rows, paths = {"aria": [], "musescore": []}, {"aria": [], "musescore": []}
    with open(tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ids = []
            for c in cols:
                if r[c]:
                    i = v.get(f"<c:{c}={r[c]}>")
                    assert i is not None, f"token absent du vocabulaire : <c:{c}={r[c]}>"
                    ids.append(i)
                else:
                    ids.append(-1)
            rows[r["source"]].append(ids)
            paths[r["source"]].append(r["path"])
    for src in rows:
        with open(ROOT / f"data/splits/{src}.tsv") as f:
            assert paths[src] == [r["path"] for r in csv.DictReader(f, delimiter="\t")], \
                f"tags.tsv désaligné avec {src}.tsv"
    return {src: np.asarray(x, dtype=np.int32) for src, x in rows.items()}


def build_sources(model_dir: Path, tok, splits=("train",), cond_keep=0.5, text_dir=None,
                  tags=None, tag_keep=(0.6, 0.3)):
    """Renvoie {nom: DocSource} pour aria, musescore et texte.
    tags : chemin de tags.tsv ; en-têtes faits des tags (compositeur exclu) au lieu des métadonnées."""
    abs_to_qwen = np.load(Path(model_dir) / "abs_to_qwen.npy")
    aria_meta = load_meta(ROOT / "data/splits/aria.tsv")
    tag_rows = load_tags(Path(tags), tok) if tags else {"aria": None, "musescore": None}
    out = {}
    for split in splits:
        out[f"aria_{split}"] = DocSource(load_split("aria", split), "midi", tok, abs_to_qwen,
                                         aria_meta, cond_keep, tag_rows["aria"], tag_keep)
        out[f"musescore_{split}"] = DocSource(load_split("musescore", split), "midi", tok,
                                              abs_to_qwen, None, cond_keep, tag_rows["musescore"], tag_keep)
        td = Path(text_dir or ROOT / "data/text")
        out[f"text_{split}"] = DocSource(load_split("fineweb_edu", split, td, np.uint32), "text")
    return out


class PackedStream(IterableDataset):
    """Flux infini de séquences [seq_len] (int64)."""

    def __init__(self, music: list, text, seq_len, text_ratio=0.0, seed=0, skip=0,
                 max_doc_tokens=None, weights=None):
        """weights : parts relatives des sources musicales, en tokens (ex. [0.79, 0.21]).
        Sans weights, toutes les sources sont mélangées document par document (pré-entraînement)."""
        if weights is not None:
            assert len(weights) == len(music)
            keep = [i for i, m in enumerate(music) if len(m)]
            weights = [weights[i] for i in keep]
        self.music = [m for m in music if len(m)]
        self.weights = None if weights is None else np.asarray(weights, float) / sum(weights)
        self.text = text if (text is not None and len(text) and text_ratio > 0) else None
        self.seq_len, self.text_ratio, self.seed, self.skip = seq_len, text_ratio, seed, skip
        self.max_doc_tokens = max_doc_tokens

    def _text_docs(self):
        t_epoch = 0
        while True:
            for i in np.random.default_rng([self.seed, 10_000 + t_epoch]).permutation(len(self.text)):
                yield self.text.get(int(i), None)
            t_epoch += 1

    def _source_docs(self, si):
        """Documents d'une source, dans son propre ordre aléatoire, époque après époque."""
        src, ep = self.music[si], 0
        while True:
            for di in np.random.default_rng([self.seed, 20_000 + si, ep]).permutation(len(src)):
                yield src.get(int(di), np.random.default_rng([self.seed, ep, si, int(di)]))
            ep += 1

    def _weighted_docs(self):
        """Avant chaque document, prend la source la plus en retard sur sa part de tokens."""
        gens = [self._source_docs(si) for si in range(len(self.music))]
        texts = self._text_docs() if self.text is not None else None
        made = np.zeros(len(self.music))
        n_text = 0
        while True:
            si = int(np.argmin(made / self.weights))
            d = next(gens[si])
            if self.max_doc_tokens:
                d = d[: self.max_doc_tokens]
            made[si] += len(d)
            yield d
            while texts is not None and n_text < self.text_ratio / (1 - self.text_ratio) * made.sum():
                d = next(texts)
                n_text += len(d)
                yield d

    def _docs(self):
        if self.weights is not None:
            yield from self._weighted_docs()
            return
        epoch = 0
        n_music = n_text = 0
        t_epoch, t_pos, t_perm = 0, 0, None
        while True:
            order = np.concatenate([np.stack([np.full(len(m), si), np.arange(len(m))], 1)
                                    for si, m in enumerate(self.music)])
            order = order[np.random.default_rng([self.seed, epoch]).permutation(len(order))]
            for si, di in order:
                rng = np.random.default_rng([self.seed, epoch, int(si), int(di)])
                d = self.music[si].get(int(di), rng)
                if self.max_doc_tokens:
                    d = d[: self.max_doc_tokens]
                n_music += len(d)
                yield d
                while self.text is not None and n_text < self.text_ratio / (1 - self.text_ratio) * n_music:
                    if t_perm is None or t_pos >= len(t_perm):
                        t_perm = np.random.default_rng([self.seed, 10_000 + t_epoch]).permutation(len(self.text))
                        t_epoch, t_pos = t_epoch + 1, 0
                    d = self.text.get(int(t_perm[t_pos]), None)
                    t_pos += 1
                    n_text += len(d)
                    yield d
            epoch += 1

    def __iter__(self):
        buf, n_buf, k = [], 0, 0
        for d in self._docs():
            buf.append(d)
            n_buf += len(d)
            while n_buf >= self.seq_len:
                flat = np.concatenate(buf)
                seq, rest = flat[: self.seq_len], flat[self.seq_len:]
                buf, n_buf = [rest], len(rest)
                if k >= self.skip:
                    yield torch.from_numpy(seq.copy())
                k += 1


def fixed_eval_set(source: DocSource, seq_len, n_seqs, seed=1234):
    """Séquences d'évaluation fixes : documents pris dans un ordre fixe, sans texte."""
    it = iter(PackedStream([source], None, seq_len, seed=seed))
    return torch.stack([next(it) for _ in range(n_seqs)]) if len(source) else None


if __name__ == "__main__":
    from transformers import AutoTokenizer
    mdir = ROOT / "models/qwen35-midi-init"
    tok = AutoTokenizer.from_pretrained(mdir)
    src = build_sources(mdir, tok, splits=("val",))
    print({k: (len(v), v.n_tokens()) for k, v in src.items()})
    s = PackedStream([src["aria_val"], src["musescore_val"]], src["text_val"], 4096, text_ratio=0.07)
    it = iter(s)
    seqs = [next(it) for _ in range(50)]
    flat = torch.cat(seqs)
    first_new = json.loads((mdir / "midi_vocab.json").read_text())["first_new_id"]
    print("part de tokens texte :", round((flat < first_new).float().mean().item(), 3))
    print(tok.decode(seqs[0][:40]))
