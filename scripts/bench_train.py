"""Banc d'essai de la vitesse d'entraînement (pas réel : avant + arrière + optimiseur).

Options testables une par une :
  --no-ckpt         sans gradient checkpointing
  --bf16-weights    poids en bf16 + AdamW torchao à arrondi stochastique
  --midi-loss       softmax restreinte aux tokens MIDI pour les cibles MIDI
  --fla-conv        convolution causale de flash-linear-attention (Triton) au lieu de PyTorch
  --compile         torch.compile sur chaque couche
  --profile         affiche les noyaux les plus coûteux

Usage : venv/bin/python scripts/bench_train.py --micro-batch 4 [options]
"""

import argparse
import time

import numpy as np
import torch

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/essai_full/final")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--bf16-weights", action="store_true")
    ap.add_argument("--midi-loss", action="store_true")
    ap.add_argument("--fla-conv", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()

    if a.fla_conv:
        import speedups
        speedups.patch_fla_conv()
    from transformers import AutoModelForCausalLM
    from losses import make_loss
    mdir = ROOT / a.model
    dtype = torch.bfloat16 if a.bf16_weights else torch.float32
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=dtype).cuda()
    model.config.use_cache = False
    if not a.no_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.compile:
        for layer in model.model.layers:
            layer.compile()
    model.train()
    import bitsandbytes as bnb
    emb = model.get_input_embeddings().weight
    if a.bf16_weights:  # arrondi stochastique : les petites mises à jour ne sont pas perdues
        from torchao.optim import AdamW8bit, _AdamW
        opts = [_AdamW([emb], lr=1e-5, bf16_stochastic_round=True),
                AdamW8bit([p for p in model.parameters() if p is not emb], lr=1e-5,
                          bf16_stochastic_round=True)]
    else:
        opts = [torch.optim.AdamW([emb], lr=1e-5, fused=True),
                bnb.optim.AdamW8bit([p for p in model.parameters() if p is not emb], lr=1e-5)]
    abs_to_qwen = np.load(mdir / "abs_to_qwen.npy")
    loss_fn = make_loss(model, abs_to_qwen, midi_only=a.midi_loss)
    midi_ids = torch.tensor(abs_to_qwen[abs_to_qwen >= 0], dtype=torch.long)

    def batch():
        # 93 % MIDI, 7 % texte, comme le mélange réel
        x = midi_ids[torch.randint(0, len(midi_ids), (a.micro_batch, a.seq))]
        x[:, : int(0.07 * a.seq)] = torch.randint(0, 200_000, (a.micro_batch, int(0.07 * a.seq)))
        return x.cuda()

    def step():
        x = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        return loss

    for _ in range(2):  # échauffement (compilation Triton)
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(a.steps):
        loss = step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / a.steps
    print(f"RESULTAT {vars(a)} -> {a.micro_batch * a.seq / dt:.0f} tok/s, "
          f"pic VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} Gio, perte {loss.item():.3f}", flush=True)

    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            step()
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))


if __name__ == "__main__":
    main()
