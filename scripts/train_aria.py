"""Affinage d'aria-medium-base avec en-têtes de tags (étape tags, version Aria).

Document : [tags gardés au hasard] <prefix piano> <S> … <E> (identifiants Aria ; les tags sont les
tokens ajoutés par add_tag_tokens_aria.py). Principaux gardés avec --tag-keep[0], avancés avec
--tag-keep[1]. Pas de texte. Mélange Aria / MuseScore en parts de tokens (PackedStream de data_mix).

Mêmes choix que train.py : poids bf16 + AdamW torchao à arrondi stochastique (8 bits pour le réseau,
états pleins pour embeddings et tête), perte fusionnée Liger, gradient checkpointing, compile par bloc,
cosinus avec échauffement, sauvegardes et reprise exacte, éval Aria / MuseScore + un échantillon.

Usage : voir scripts/run_aria_tags.sh
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from add_tag_tokens_aria import tag_value  # noqa: E402
from aria_model import AriaLM  # noqa: E402
from data_mix import PackedStream, fixed_eval_set  # noqa: E402
from tokenize_dataset import load_split  # noqa: E402
from train import save_ckpt  # noqa: E402


def piano_generation_ids(vocab_size_aria=17727):
    """Tokens Aria permis en génération : notes, débuts, durées, <T>, <D>, <E> (pas d'autre instrument)."""
    from ariautils.tokenizer import AbsTokenizer
    T = AbsTokenizer()
    ok = []
    for i in range(vocab_size_aria):
        t = T.id_to_tok[i]
        if (isinstance(t, tuple) and t[0] in ("piano", "onset", "dur")) or t in ("<T>", "<D>", "<E>"):
            ok.append(i)
    return ok, T.tok_to_id["<E>"], [T.tok_to_id[("prefix", "instrument", "piano")], T.tok_to_id["<S>"]]


def longest_time_run(chunks, doc):
    """Plus longue série de <T> consécutifs dans un document (ligne de .idx : chunk, row, off, len)."""
    from ariautils.tokenizer import AbsTokenizer
    tt = longest_time_run.tt = getattr(longest_time_run, "tt", None) or AbsTokenizer().tok_to_id["<T>"]
    ci, _, off, ln = (int(x) for x in doc)
    isT = np.asarray(chunks[ci][0][off:off + ln]) == tt
    if not isT.any():
        return 0
    d = np.diff(np.r_[0, isT.astype(np.int8), 0])
    return int((np.where(d == -1)[0] - np.where(d == 1)[0]).max())


def _ids():
    from ariautils.tokenizer import AbsTokenizer
    t = AbsTokenizer()
    return t.tok_to_id["<S>"], t.tok_to_id["<T>"]


S_ID, T_ID = _ids()


class AriaDocSource:
    """Documents d'un split, précédés de leurs tags (même interface que data_mix.DocSource)."""

    def __init__(self, chunks, tags, n_primary, keep, max_time_run=None, crop=0):
        self.chunks, self.tags, self.n_primary, self.keep, self.crop = chunks, tags, n_primary, keep, crop
        self.docs = np.concatenate([np.concatenate([np.full((len(idx), 1), ci), idx], 1)
                                    for ci, (_, idx) in enumerate(chunks)])
        self.excluded = []
        if max_time_run:  # écarte les fichiers corrompus à silences géants (séries de <T>, 5 s chacun)
            keep_rows = [i for i, d in enumerate(self.docs) if longest_time_run(self.chunks, d) <= max_time_run]
            self.excluded = [int(d[1]) for i, d in enumerate(self.docs) if i not in set(keep_rows)]
            self.docs = self.docs[keep_rows]

    def __len__(self):
        return len(self.docs)

    def n_tokens(self):
        return int(self.docs[:, 3].sum())

    def header(self, row, rng):
        out = []
        for j, i in enumerate(self.tags[row]):
            if i >= 0 and rng.random() < self.keep[0 if j < self.n_primary else 1]:
                out.append(int(i))
        return out

    def get(self, i, rng):
        ci, row, off, ln = (int(x) for x in self.docs[i])
        raw = np.asarray(self.chunks[ci][0][off:off + ln], dtype=np.int64)
        if self.crop and ln > self.crop + 64:
            raw = self.cropped(raw, rng)
        return np.concatenate([self.header(row, rng), raw]).astype(np.int64)

    def cropped(self, raw, rng):
        """Extrait de self.crop tokens, au début (1 fois sur 4) ou juste après un <T> pris au hasard,
        précédé des préfixes et de <S> : l'en-tête de tags accompagne ainsi chaque fenêtre (essai du 03/12)."""
        s = int(np.nonzero(raw == S_ID)[0][0]) + 1
        music = raw[s:]
        cand = np.nonzero(music[:len(music) - self.crop] == T_ID)[0] + 1
        start = 0 if (len(cand) == 0 or rng.random() < 0.25) else int(rng.choice(cand))
        return np.concatenate([raw[:s], music[start:start + self.crop]])


def load_tags_aria(tsv, cfg):
    """tags.tsv -> {source: int32 [lignes, colonnes]} d'identifiants (-1 = inconnu), aligné sur les splits."""
    cols = cfg["tag_primary"] + cfg["tag_advanced"]
    tt = cfg["tag_tokens"]
    rows, paths = {"aria": [], "musescore": []}, {"aria": [], "musescore": []}
    with open(tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["source"]].append([tt[f"<c:{c}={tag_value(c, r[c])}>"] if r[c] else -1 for c in cols])
            paths[r["source"]].append(r["path"])
    for src in rows:
        with open(ROOT / f"data/splits/{src}.tsv") as f:
            assert paths[src] == [r["path"] for r in csv.DictReader(f, delimiter="\t")], f"désaligné : {src}"
    return {s: np.asarray(x, dtype=np.int32) for s, x in rows.items()}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="models/aria-medium-tags-init")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", default="data/tags/tags.tsv")
    ap.add_argument("--tag-keep", default="0.6,0.5")
    ap.add_argument("--mix", default="aria=0.75,musescore=0.25")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--tokens-per-step", type=float, default=262144)
    ap.add_argument("--total-tokens", type=float, required=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--emb-lr", type=float, default=1e-4, help="embeddings et tête (les tags partent de zéro)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-seqs", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--save-best", default="musescore")
    ap.add_argument("--sample-tokens", type=int, default=1024)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-time-run", type=int, default=20,
                    help="MuseScore : écarte les documents ayant plus de N <T> d'affilée (fichiers à silences géants)")
    ap.add_argument("--crop", type=int, default=0,
                    help="entraînement : extraits de N tokens de musique, chacun précédé de l'en-tête (0 = morceaux entiers)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    a = parse_args()
    out, init_dir = ROOT / a.out, ROOT / a.init
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok_per_micro = a.micro_batch * a.seq_len
    accum = max(1, round(a.tokens_per_step / tok_per_micro))
    tok_per_step = accum * tok_per_micro
    total_steps = math.ceil(a.total_tokens / tok_per_step)
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)
    warmup = max(1, int(a.warmup * total_steps))

    model = AriaLM.load(init_dir)
    cfg = model.cfg
    model.grad_ckpt = True
    if not a.no_compile:
        for blk in model.model.encode_layers:
            blk.compile()
    emb, head = model.model.tok_embeddings.weight, model.lm_head.weight
    big = [p for p in model.parameters() if p is not emb and p is not head and p.ndim >= 2]
    small = [p for p in model.parameters() if p is not emb and p is not head and p.ndim < 2]
    from torchao.optim import AdamW8bit, _AdamW
    opts = [_AdamW([emb, head], lr=a.emb_lr, betas=(0.9, 0.95), weight_decay=0.0, bf16_stochastic_round=True),
            AdamW8bit([{"params": big, "weight_decay": a.weight_decay}, {"params": small, "weight_decay": 0.0}],
                      lr=a.lr, betas=(0.9, 0.95), bf16_stochastic_round=True)]

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in opts]

    class Sched:  # interface attendue par save_ckpt
        def state_dict(self):
            return [s.state_dict() for s in scheds]

    loss_fn = LigerFusedLinearCrossEntropyLoss()

    state = {"step": 0, "tokens": 0, "seqs": 0}
    if a.resume:
        ckpts = sorted(p for p in out.glob("ckpt_*") if not p.name.endswith(".tmp"))
        if ckpts:
            c = ckpts[-1]
            model.load_state_dict(torch.load(c / "model.pt", map_location="cuda"))
            ts = torch.load(c / "train_state.pt", map_location="cpu", weights_only=False)
            for o, sd in zip(opts, ts["opts"]):
                o.load_state_dict(sd)
            for s, sd in zip(scheds, ts["sched"]):
                s.load_state_dict(sd)
            state = ts["state"]
            torch.set_rng_state(ts["torch_rng"])
            torch.cuda.set_rng_state(ts["cuda_rng"])
            print(f"Reprise depuis {c.name} (pas {state['step']}, {state['tokens'] / 1e6:.1f} M tokens)")

    # ---- données
    keep = tuple(float(x) for x in a.tag_keep.split(","))
    tags = load_tags_aria(ROOT / a.tags, cfg)
    n_primary = len(cfg["tag_primary"])
    src = {f"{s}_{sp}": AriaDocSource(load_split(s, sp), tags[s], n_primary, keep,
                                      a.max_time_run if s == "musescore" else None,
                                      a.crop if sp == "train" else 0)
           for s in ("aria", "musescore") for sp in ("train", "val")}
    for k, v in src.items():
        if v.excluded:
            print(f"{k} : {len(v.excluded)} document(s) écarté(s) (silences géants), lignes {v.excluded}")
    mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
    names = [k for k in ("musescore", "aria") if mix.get(k, 0) > 0]
    stream = PackedStream([src[f"{k}_train"] for k in names], None, a.seq_len, 0.0, seed=a.seed,
                          skip=state["seqs"], weights=[mix[k] for k in names])
    loader = iter(DataLoader(stream, batch_size=a.micro_batch, num_workers=1, prefetch_factor=4, pin_memory=True))
    eval_sets = {k: fixed_eval_set(src[f"{k}_val"], a.seq_len, a.eval_seqs) for k in ("aria", "musescore")}
    allowed, eos, start = piano_generation_ids()
    vdoc = src["musescore_val"].get(0, np.random.default_rng(0))
    sample_prompt = [int(t) for t in vdoc[:list(vdoc).index(start[1]) + 1]]  # tags + prefix + <S>

    run_cfg = {**vars(a), "accum": accum, "tokens_per_step_reel": tok_per_step, "total_steps": total_steps,
               "warmup_steps": warmup, "tokens_train": {k: v.n_tokens() for k, v in src.items()}}
    (out / "config.json").write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False))
    print(json.dumps({k: run_cfg[k] for k in ("accum", "tokens_per_step_reel", "total_steps", "warmup_steps",
                                              "lr", "emb_lr", "mix", "tag_keep")}))
    log = open(out / "log.jsonl", "a")
    (out / "samples").mkdir(exist_ok=True)

    def loss_of(x):
        h = model.hidden(x)
        return loss_fn(head, h[:, :-1].reshape(-1, h.size(-1)), x[:, 1:].reshape(-1))

    @torch.no_grad()
    def evaluate():
        model.eval()
        r = {}
        for k, xs in eval_sets.items():
            tot = 0.0
            for i in range(0, len(xs), a.micro_batch):
                x = xs[i:i + a.micro_batch].cuda()
                tot += loss_of(x).item() * len(x)
            r[k] = tot / len(xs)
        model.train()
        return r

    @torch.no_grad()
    def sample(step):
        from generate import T
        model.eval()
        torch.manual_seed(step)
        with torch.compiler.set_stance("force_eager"):
            ids = model.generate(sample_prompt, a.sample_tokens, allowed, {eos}, time_id=T.tok_to_id["<T>"])
        model.train()
        info = {"tokens_generes": len(ids)}
        if not any(isinstance(t, tuple) and t[0] == "piano" for t in T.decode(ids)):
            info.update(valide=False, erreur="aucune note (silence)")
            return info
        try:
            seq = T.decode(start + ids)
            if seq[-1] != "<E>":
                seq = seq + ["<E>"]
            md = T.detokenize(seq)
            md.to_midi().save(out / "samples" / f"step_{step:06d}.mid")
            info.update(valide=True, notes=len(md.note_msgs))
        except Exception as e:  # noqa: BLE001
            info.update(valide=False, erreur=f"{type(e).__name__}: {e}"[:200])
        return info

    def do_eval(step):
        r, s = evaluate(), sample(step)
        rec = {"step": step, "tokens": state["tokens"], "eval": r, "sample": s}
        msg = ""
        if a.save_best:
            if r[a.save_best] < state.get("best", float("inf")):
                model.save(out / "best")
                (out / "best" / "best.json").write_text(json.dumps({"step": step, "eval": r}))
                state["best"], state["best_step"] = r[a.save_best], step
                msg = " | meilleur → best/"
            rec["best"] = {"value": state["best"], "step": state["best_step"]}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"  éval pas {step} : " + ", ".join(f"{k} {v:.3f}" for k, v in r.items())
              + f" | échantillon : {s['tokens_generes']} tokens, "
              + (f"valide, {s['notes']} notes" if s["valide"] else s["erreur"]) + msg, flush=True)

    if state["step"] == 0:
        do_eval(0)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    params = [p for p in model.parameters() if p.requires_grad]
    while state["step"] < total_steps:
        t0 = time.time()
        tot = 0.0
        for _ in range(accum):
            x = next(loader).cuda(non_blocking=True)
            loss = loss_of(x)
            (loss / accum).backward()
            tot += loss.item() / accum
            state["seqs"] += a.micro_batch
        gnorm = torch.nn.utils.clip_grad_norm_(params, a.clip).item()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        for s in scheds:
            s.step()
        state["step"] += 1
        state["tokens"] += tok_per_step
        dt = time.time() - t0
        rec = {"step": state["step"], "tokens": state["tokens"], "loss": tot, "gnorm": gnorm,
               "lr": float(opts[-1].param_groups[0]["lr"]), "tok_s": tok_per_step / dt,
               "vram_gio": torch.cuda.max_memory_allocated() / 2**30}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"pas {state['step']}/{total_steps} perte {tot:.4f} gnorm {gnorm:.2f} lr {rec['lr']:.2e} "
              f"{rec['tok_s']:.0f} tok/s VRAM {rec['vram_gio']:.1f} Gio "
              f"reste {(total_steps - state['step']) * dt / 3600:.1f} h", flush=True)
        if state["step"] % a.eval_every == 0 or state["step"] == total_steps:
            do_eval(state["step"])
        if state["step"] % a.save_every == 0 and state["step"] < total_steps:
            save_ckpt(out, state["step"], model, opts, Sched(), state)

    model.save(out / "final")
    print("Modèle final :", out / "final")


if __name__ == "__main__":
    main()
