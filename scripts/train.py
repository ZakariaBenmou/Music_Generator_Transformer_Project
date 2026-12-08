"""Pré-entraînement de Qwen3.5 au vocabulaire MIDI élargi (étapes 6 et 7).

Deux phases :
  --phase emb   seuls les embeddings (liés à la tête de sortie) s'entraînent,
                et seulement les lignes des nouveaux tokens ;
  --phase full  entraînement complet (pas de LoRA).

Choix techniques :
- par défaut, poids bf16 + AdamW torchao à arrondi stochastique (--precision fp32-master
  pour les poids maîtres fp32 de l'essai), convolution Triton de fla, torch.compile par
  couche, gradient checkpointing (≈ 5 500 tok/s contre 2 900 pour l'essai) ;
- perte fusionnée Liger : les logits (vocabulaire de 251 k) ne sont jamais matérialisés ;
- AdamW 8 bits pour le réseau, AdamW à états fp32 pour les embeddings ;
- cosinus avec échauffement, tokens par pas fixés par accumulation de gradient ;
- sauvegardes régulières et reprise exacte (modèle, optimiseurs, position dans le flux) ;
- évaluation : perte Aria / MuseScore / texte, plus une continuation MIDI sauvegardée.

Exemples :
  venv/bin/python scripts/train.py --phase emb  --out runs/essai_emb  --total-tokens 20e6
  venv/bin/python scripts/train.py --phase full --init runs/essai_emb/final --out runs/essai_full --total-tokens 80e6
  (ajouter --resume pour reprendre un run interrompu)
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from data_mix import PackedStream, build_sources, fixed_eval_set  # noqa: E402
import speedups  # noqa: E402

EXTRA_FILES = ["abs_to_qwen.npy", "midi_vocab.json"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="models/qwen35-midi-init", help="modèle de départ")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", choices=["emb", "full"], required=True)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--precision", choices=["bf16-sr", "fp32-master"], default="bf16-sr",
                    help="bf16-sr : poids bf16 + AdamW torchao à arrondi stochastique (≈ +30 %%) ; "
                         "fp32-master : poids maîtres fp32 + autocast (réglage de l'essai)")
    ap.add_argument("--no-fla-conv", action="store_true", help="garder la convolution PyTorch")
    ap.add_argument("--no-compile", action="store_true", help="désactiver torch.compile")
    ap.add_argument("--tokens-per-step", type=float, default=524288)
    ap.add_argument("--total-tokens", type=float, required=True)
    ap.add_argument("--lr", type=float, default=None, help="défaut : 1e-3 (emb) / 1e-4 (full)")
    ap.add_argument("--emb-lr", type=float, default=None, help="LR des embeddings en phase full (défaut 2 x lr)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction des pas d'échauffement")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--text-ratio", type=float, default=0.07)
    ap.add_argument("--musescore-in-train", action="store_true",
                    help="mettre MuseScore dans le mélange (sinon réservé à l'affinage)")
    ap.add_argument("--mix", default="",
                    help="parts en tokens, ex. musescore=0.75,aria=0.20,text=0.05 (affinage) ; "
                         "remplace --musescore-in-train et --text-ratio")
    ap.add_argument("--save-best", default="", help="exporter dans best/ quand cette perte d'éval baisse (ex. musescore)")
    ap.add_argument("--patience", type=int, default=0, help="arrêt après N évals sans progrès (0 : jamais)")
    ap.add_argument("--sample-source", choices=["aria", "musescore"], default="aria",
                    help="source du début de morceau pour les échantillons d'éval")
    ap.add_argument("--cond-keep", type=float, default=0.5)
    ap.add_argument("--tags", default="", help="tags.tsv (build_tags.py) : en-têtes faits de ces tags "
                    "au lieu des métadonnées ; le modèle doit contenir leurs tokens (add_tag_tokens.py)")
    ap.add_argument("--tag-keep", default="0.6,0.3", help="probabilité de garder un tag principal, avancé")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-seqs", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--sample-tokens", type=int, default=1536)
    ap.add_argument("--max-steps", type=int, default=0, help="arrêt anticipé (test)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.lr is None:
        a.lr = 1e-3 if a.phase == "emb" else 1e-4
    if a.emb_lr is None:
        a.emb_lr = a.lr if a.phase == "emb" else 2 * a.lr
    return a


class OnlyAllowed(LogitsProcessor):
    """Restreint la génération aux tokens MIDI (+ </midi>, <|endoftext|>)."""

    def __init__(self, allowed, vocab_rows):
        self.mask = torch.full((vocab_rows,), float("-inf"))
        self.mask[allowed] = 0

    def __call__(self, input_ids, scores):
        return scores + self.mask.to(scores.device)[: scores.shape[-1]]


def lm_loss(model, x, loss_fn):
    hidden = model.model(input_ids=x).last_hidden_state
    h = hidden[:, :-1].reshape(-1, hidden.size(-1))
    return loss_fn(model.lm_head.weight, h, x[:, 1:].reshape(-1))


@torch.no_grad()
def evaluate(model, sets, loss_fn, micro_batch):
    model.eval()
    res = {}
    for name, xs in sets.items():
        tot = 0.0
        for i in range(0, len(xs), micro_batch):
            x = xs[i:i + micro_batch].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot += lm_loss(model, x, loss_fn).item() * len(x)
        res[name] = tot / len(xs)
    model.train()
    return res


@torch.no_grad()
def sample_midi(model, tok, prompt, allowed, abs_to_qwen, path):
    """Continuation d'un début de morceau de validation ; écrit le MIDI s'il est décodable."""
    from ariautils.tokenizer import AbsTokenizer
    model.eval()
    gen_cfg = dict(max_new_tokens=len(prompt["new"]), do_sample=True, temperature=1.0, top_p=0.95,
                   logits_processor=[OnlyAllowed(allowed, model.get_input_embeddings().weight.shape[0])],
                   eos_token_id=[tok.convert_tokens_to_ids("</midi>"), tok.eos_token_id],
                   pad_token_id=tok.eos_token_id, use_cache=True)
    # force_eager : pas de recompilation à chaque longueur pendant le décodage
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.compiler.set_stance("force_eager"):
        out = model.generate(prompt["ids"].cuda().unsqueeze(0), **gen_cfg)[0].cpu().numpy()
    model.train()
    q2a = {int(q): i for i, q in enumerate(abs_to_qwen) if q >= 0}
    start = int(np.where(out == tok.convert_tokens_to_ids("<midi>"))[0][0]) + 1
    abs_ids = [q2a[int(t)] for t in out[start:] if int(t) in q2a]
    T = AbsTokenizer()
    info = {"tokens_generes": int(len(out) - len(prompt["ids"]))}
    try:
        seq = T.decode(abs_ids)
        if seq[-1] != "<E>":
            seq = seq + ["<E>"]
        md = T.detokenize(seq)
        md.to_midi().save(path)
        n_prompt = sum(1 for t in prompt["ids"].tolist() if t in q2a
                       and str(T.id_to_tok[q2a[t]][0]) == "piano")
        # max(0, …) : la dernière note du prompt peut être tronquée
        info.update(valide=True, notes=max(0, len(md.note_msgs) - n_prompt), notes_prompt=n_prompt,
                    fichier=str(path))
    except Exception as e:  # noqa: BLE001
        info.update(valide=False, erreur=f"{type(e).__name__}: {e}"[:200])
    return info


def save_ckpt(out, step, model, opts, sched, state, keep=2):
    d = out / f"ckpt_{step:06d}"
    tmp = d.with_name(d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), tmp / "model.pt")
    torch.save({"opts": [o.state_dict() for o in opts], "sched": sched.state_dict(),
                "state": state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state()}, tmp / "train_state.pt")
    tmp.rename(d)
    for old in sorted(out.glob("ckpt_*"))[:-keep]:
        if not old.name.endswith(".tmp"):
            shutil.rmtree(old)


def export(out_dir, model, tok, init_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(out_dir, state_dict=sd)
    tok.save_pretrained(out_dir)
    for f in EXTRA_FILES:
        shutil.copy(init_dir / f, out_dir / f)


def main():
    a = parse_args()
    out, init_dir = ROOT / a.out, ROOT / a.init
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = AutoTokenizer.from_pretrained(init_dir)
    meta = json.loads((init_dir / "midi_vocab.json").read_text())
    first_new = meta["first_new_id"]
    abs_to_qwen = np.load(init_dir / "abs_to_qwen.npy")
    allowed = [int(x) for x in abs_to_qwen[abs_to_qwen >= 0]] + [
        tok.convert_tokens_to_ids("</midi>"), tok.eos_token_id]

    # ---- pas, accumulation
    tok_per_micro = a.micro_batch * a.seq_len
    accum = max(1, round(a.tokens_per_step / tok_per_micro))
    tok_per_step = accum * tok_per_micro
    total_steps = math.ceil(a.total_tokens / tok_per_step)
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)
    warmup = max(1, int(a.warmup * total_steps))

    # ---- modèle
    if not a.no_fla_conv:
        speedups.patch_fla_conv()
    bf16 = a.precision == "bf16-sr"
    model = AutoModelForCausalLM.from_pretrained(
        init_dir, dtype=torch.bfloat16 if bf16 else torch.float32).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not a.no_compile:
        for layer in model.model.layers:
            layer.compile()
    emb = model.get_input_embeddings().weight
    assert model.lm_head.weight is emb, "embeddings et tête de sortie doivent être liés"

    if a.phase == "emb":
        for p in model.parameters():
            p.requires_grad_(False)
        emb.requires_grad_(True)
        emb.register_hook(lambda g: torch.cat([torch.zeros_like(g[:first_new]), g[first_new:]]))
    others_decay = [p for n, p in model.named_parameters()
                    if p.requires_grad and p is not emb and p.ndim >= 2]
    others_nodecay = [p for n, p in model.named_parameters()
                      if p.requires_grad and p is not emb and p.ndim < 2]
    groups = [{"params": others_decay, "weight_decay": a.weight_decay},
              {"params": others_nodecay, "weight_decay": 0.0}]
    if bf16:
        # poids bf16 : arrondi stochastique pour ne pas perdre les petites mises à jour
        from torchao.optim import AdamW8bit, _AdamW
        opts = [_AdamW([emb], lr=a.emb_lr, betas=(0.9, 0.95), weight_decay=0.0,
                       bf16_stochastic_round=True)]
        if others_decay or others_nodecay:
            opts.append(AdamW8bit(groups, lr=a.lr, betas=(0.9, 0.95), bf16_stochastic_round=True))
    else:
        opts = [torch.optim.AdamW([emb], lr=a.emb_lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)]
        if others_decay or others_nodecay:
            import bitsandbytes as bnb
            opts.append(bnb.optim.AdamW8bit(groups, lr=a.lr, betas=(0.9, 0.95)))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    class MultiSched:
        def __init__(self):
            self.s = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in opts]

        def step(self):
            for s in self.s:
                s.step()

        def state_dict(self):
            return [s.state_dict() for s in self.s]

        def load_state_dict(self, sd):
            for s, d in zip(self.s, sd):
                s.load_state_dict(d)

    sched = MultiSched()
    loss_fn = LigerFusedLinearCrossEntropyLoss()

    # ---- reprise
    state = {"step": 0, "tokens": 0, "seqs": 0}
    if a.resume:
        ckpts = sorted(p for p in out.glob("ckpt_*") if not p.name.endswith(".tmp"))
        if ckpts:
            c = ckpts[-1]
            model.load_state_dict(torch.load(c / "model.pt", map_location="cuda"))
            ts = torch.load(c / "train_state.pt", map_location="cpu", weights_only=False)
            for o, sd in zip(opts, ts["opts"]):
                o.load_state_dict(sd)
            sched.load_state_dict(ts["sched"])
            state = ts["state"]
            torch.set_rng_state(ts["torch_rng"])
            torch.cuda.set_rng_state(ts["cuda_rng"])
            print(f"Reprise depuis {c.name} (pas {state['step']}, {state['tokens'] / 1e6:.1f} M tokens)")

    # ---- données
    src = build_sources(init_dir, tok, splits=("train", "val"), cond_keep=a.cond_keep,
                        tags=(ROOT / a.tags) if a.tags else None,
                        tag_keep=tuple(float(x) for x in a.tag_keep.split(",")))
    if a.mix:
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        assert set(mix) <= {"aria", "musescore", "text"} and abs(sum(mix.values()) - 1) < 1e-6, mix
        names = [k for k in ("musescore", "aria") if mix.get(k, 0) > 0]
        stream = PackedStream([src[f"{k}_train"] for k in names], src["text_train"], a.seq_len,
                              mix.get("text", 0.0), seed=a.seed, skip=state["seqs"],
                              weights=[mix[k] for k in names])
    else:
        music = [src["aria_train"]] + ([src["musescore_train"]] if a.musescore_in_train else [])
        stream = PackedStream(music, src["text_train"], a.seq_len, a.text_ratio, seed=a.seed,
                              skip=state["seqs"])
    loader = iter(DataLoader(stream, batch_size=a.micro_batch, num_workers=1,
                             prefetch_factor=4, pin_memory=True))
    eval_sets = {k: fixed_eval_set(src[f"{k}_val"], a.seq_len, a.eval_seqs)
                 for k in ("aria", "musescore", "text")}
    eval_sets = {k: v for k, v in eval_sets.items() if v is not None}
    vsrc = src[f"{a.sample_source}_val"]
    vdoc = next(d for d in (vsrc.get(i, np.random.default_rng(0)) for i in range(len(vsrc)))
                if len(d) > 1800)  # assez long pour un début de 600 tokens et une vraie suite
    p_end = int(np.where(vdoc == tok.convert_tokens_to_ids("<midi>"))[0][0]) + 1 + 600
    prompt = {"ids": torch.from_numpy(vdoc[:p_end]), "new": range(a.sample_tokens)}

    cfg = {**vars(a), "accum": accum, "tokens_per_step_reel": tok_per_step,
           "total_steps": total_steps, "warmup_steps": warmup, "params_entraines": n_train,
           "tokens_train": {k: v.n_tokens() for k, v in src.items()}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(json.dumps({k: cfg[k] for k in ("phase", "accum", "tokens_per_step_reel", "total_steps",
                                          "warmup_steps", "params_entraines", "lr", "emb_lr")}))
    log = open(out / "log.jsonl", "a")
    (out / "samples").mkdir(exist_ok=True)

    def do_eval(step):
        r = evaluate(model, eval_sets, loss_fn, a.micro_batch)
        s = sample_midi(model, tok, prompt, allowed, abs_to_qwen, out / "samples" / f"step_{step:06d}.mid")
        rec = {"step": step, "tokens": state["tokens"], "eval": r, "sample": s}
        best_msg = ""
        if a.save_best:
            v = r[a.save_best]
            if v < state.get("best", float("inf")):
                export(out / "best", model, tok, init_dir)
                (out / "best" / "best.json").write_text(json.dumps({"step": step, "eval": r}))
                state["best"], state["best_step"], state["bad_evals"] = v, step, 0
                best_msg = " | meilleur → best/"
            else:
                state["bad_evals"] = state.get("bad_evals", 0) + 1
                best_msg = f" | pas de progrès ({state['bad_evals']}/{a.patience or '∞'})"
            rec["best"] = {"value": state["best"], "step": state["best_step"]}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"  éval pas {step} : " + ", ".join(f"{k} {v:.3f}" for k, v in r.items())
              + f" | échantillon : {s['tokens_generes']} tokens, "
              + (f"valide, {s['notes']} notes générées" if s["valide"] else s["erreur"])
              + best_msg, flush=True)

    if state["step"] == 0:
        do_eval(0)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    while state["step"] < total_steps:
        t0 = time.time()
        tot = 0.0
        for _ in range(accum):
            x = next(loader).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lm_loss(model, x, loss_fn)
            (loss / accum).backward()
            tot += loss.item() / accum
            state["seqs"] += a.micro_batch
        params = [p for p in model.parameters() if p.requires_grad]
        gnorm = torch.nn.utils.clip_grad_norm_(params, a.clip).item()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        state["step"] += 1
        state["tokens"] += tok_per_step
        dt = time.time() - t0
        rec = {"step": state["step"], "tokens": state["tokens"], "loss": tot, "gnorm": gnorm,
               "lr": float(opts[-1].param_groups[0]["lr"]),  # tenseur chez torchao
               "tok_s": tok_per_step / dt,
               "vram_gio": torch.cuda.max_memory_allocated() / 2**30}
        log.write(json.dumps(rec) + "\n"); log.flush()
        eta = (total_steps - state["step"]) * dt / 3600
        print(f"pas {state['step']}/{total_steps} perte {tot:.4f} gnorm {gnorm:.2f} "
              f"lr {rec['lr']:.2e} {rec['tok_s']:.0f} tok/s VRAM {rec['vram_gio']:.1f} Gio "
              f"reste {eta:.1f} h", flush=True)
        if state["step"] % a.eval_every == 0 or state["step"] == total_steps:
            do_eval(state["step"])
            if a.patience and state.get("bad_evals", 0) >= a.patience:
                print(f"Arrêt anticipé : {a.patience} évals sans progrès sur {a.save_best} "
                      f"(meilleur {state['best']:.4f} au pas {state['best_step']})", flush=True)
                break
        if state["step"] % a.save_every == 0 and state["step"] < total_steps:
            save_ckpt(out, state["step"], model, opts, sched, state)

    export(out / "final", model, tok, init_dir)
    print("Modèle final :", out / "final")


if __name__ == "__main__":
    main()
