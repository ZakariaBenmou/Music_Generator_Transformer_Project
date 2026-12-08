"""Vérifie que Qwen3.5 (partie texte) tient sur le GPU en entraînement.

Passe avant + arrière en bf16, gradient checkpointing, perte fusionnée Liger
(les logits 248k x contexte ne sont jamais matérialisés), AdamW 8 bits.

Usage : venv/bin/python scripts/gpu_smoke_test.py [--model models/...] [--seq 4096] [--batch 1]
"""

import argparse
import time

import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from transformers import AutoModelForCausalLM, AutoTokenizer


def lm_loss(model, input_ids, loss_fn):
    """Perte causale sans matérialiser les logits."""
    hidden = model.model(input_ids=input_ids).last_hidden_state
    h = hidden[:, :-1].reshape(-1, hidden.size(-1))
    y = input_ids[:, 1:].reshape(-1)
    return loss_fn(model.lm_head.weight, h, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.5-0.8B-Base")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda")
    print(type(model).__name__, f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} M paramètres",
          "| len(tokenizer) =", len(tok), "| embeddings =", tuple(model.get_input_embeddings().weight.shape))

    # Le texte tient-il encore ? (vérifie aussi le chargement des poids)
    model.eval()
    with torch.no_grad():
        ids = tok("The piano sonata in C major was composed by", return_tensors="pt").to("cuda")
        out = model.generate(**ids, max_new_tokens=12, do_sample=False)
    print("Génération :", repr(tok.decode(out[0])))

    model.train()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-5)
    loss_fn = LigerFusedLinearCrossEntropyLoss()
    torch.cuda.reset_peak_memory_stats()
    for step in range(a.steps):
        x = torch.randint(0, 200_000, (a.batch, a.seq), device="cuda")
        torch.cuda.synchronize(); t0 = time.time()
        loss = lm_loss(model, x, loss_fn)
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); dt = time.time() - t0
        print(f"pas {step}: perte {loss.item():.3f}, {dt:.2f} s, "
              f"{a.batch * a.seq / dt:.0f} tokens/s, pic VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} Gio")


if __name__ == "__main__":
    main()
