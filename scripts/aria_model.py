"""Réimplémentation légère d'aria-medium-base (loubb/aria-medium-base, Apache-2.0).

Même architecture et mêmes noms de poids que modeling_aria.py (chargement direct du safetensors),
mais sans le code de cache de transformers 4.45, cassé avec notre version :
  - blocs pré-LayerNorm, QKV fusionnés, RoPE « moitiés » de base 500 000, SwiGLU, tête non liée ;
  - entraînement : attention SDPA causale, gradient checkpointing optionnel ;
  - génération : cache KV statique, échantillonnage température / top-p, liste de tokens permis,
    guidage sans classifieur optionnel (second cache pour la version sans tags).
Le vocabulaire peut être agrandi (tokens de tags, add_tag_tokens_aria.py) : config["tag_tokens"].
config["tag_emb_scale"] (s, défaut 1) : les lignes d'embedding des tags sont stockées divisées par s et
multipliées par s à la lecture ; avec Adam, leur pas d'apprentissage effectif est ainsi s fois plus grand.

Vérification : scripts/aria_model.py --check compare les logits à ceux du code d'origine.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d // n_heads
        self.mixed_qkv = nn.Linear(d, 3 * d, bias=False)
        self.att_proj_linear = nn.Linear(d, d, bias=False)
        self.ff_gate_proj = nn.Linear(d, d_ff, bias=False)
        self.ff_up_proj = nn.Linear(d, d_ff, bias=False)
        self.ff_down_proj = nn.Linear(d_ff, d, bias=False)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x, cos, sin, cache=None, pos=0):
        b, s, d = x.shape
        q, k, v = self.mixed_qkv(self.norm1(x)).chunk(3, -1)
        q, k, v = (t.view(b, s, self.n_heads, self.d_head) for t in (q, k, v))
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (b, h, s, dh)
        if cache is None:
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            ck, cv = cache
            ck[:, :, pos:pos + s] = k
            cv[:, :, pos:pos + s] = v
            k, v = ck[:, :, :pos + s], cv[:, :, :pos + s]
            if s == 1:
                att = F.scaled_dot_product_attention(q, k, v)
            else:  # pré-remplissage (pos = 0 en pratique)
                mask = torch.ones(s, pos + s, dtype=torch.bool, device=x.device).tril(pos)
                att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.att_proj_linear(att.transpose(1, 2).reshape(b, s, d))
        h = self.norm2(x)
        return x + self.ff_down_proj(F.silu(self.ff_gate_proj(h)) * self.ff_up_proj(h))


def rope(x, cos, sin):
    """RoPE d'Aria : première moitié / seconde moitié de chaque tête. x : (b, s, h, dh)."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    c, s_ = cos[None, :, None].to(x.dtype), sin[None, :, None].to(x.dtype)
    return torch.cat([x1 * c - x2 * s_, x2 * c + x1 * s_], -1)


class Inner(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden_size"]
        self.tok_embeddings = nn.Embedding(cfg["vocab_size"], d)
        self.encode_layers = nn.ModuleList(
            Block(d, cfg["num_attention_heads"], cfg["intermediate_size"]) for _ in range(cfg["num_hidden_layers"]))
        self.out_layer_norm = nn.LayerNorm(d)


class AriaLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = Inner(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
        dh = cfg["hidden_size"] // cfg["num_attention_heads"]
        freqs = 1.0 / (500000 ** (torch.arange(0, dh, 2).float() / dh))
        ang = torch.outer(torch.arange(cfg["max_seq_len"]).float(), freqs)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        self.grad_ckpt = False
        self.tag_scale = float(cfg.get("tag_emb_scale", 1.0))
        self.tag_start = min(cfg["tag_tokens"].values()) if cfg.get("tag_tokens") else cfg["vocab_size"]

    # ---------------------------------------------------------------- entraînement
    def hidden(self, ids, caches=None, pos=0):
        x = self.model.tok_embeddings(ids)
        if self.tag_scale != 1.0:
            x = torch.where((ids >= self.tag_start)[..., None], x * self.tag_scale, x)
        cos, sin = self.cos[pos:pos + ids.shape[1]], self.sin[pos:pos + ids.shape[1]]
        for i, blk in enumerate(self.model.encode_layers):
            if caches is not None:
                x = blk(x, cos, sin, caches[i], pos)
            elif self.grad_ckpt and self.training:
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        return self.model.out_layer_norm(x)

    def forward(self, ids):
        return self.lm_head(self.hidden(ids))

    # ---------------------------------------------------------------- chargement
    @classmethod
    def load(cls, path, dtype=torch.bfloat16, device="cuda"):
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        with torch.device("meta"):
            m = cls(cfg)
        sd = load_file(path / "model.safetensors")
        m.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True, assign=True)
        dh = cfg["hidden_size"] // cfg["num_attention_heads"]
        freqs = 1.0 / (500000 ** (torch.arange(0, dh, 2).float() / dh))
        ang = torch.outer(torch.arange(cfg["max_seq_len"]).float(), freqs)
        m.cos, m.sin = ang.cos(), ang.sin()
        return m.to(device)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in self.state_dict().items()}
        save_file(sd, path / "model.safetensors")
        cfg = {k: v for k, v in self.cfg.items() if k not in ("auto_map", "architectures", "torch_dtype")}
        (path / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))

    # ---------------------------------------------------------------- génération
    @torch.no_grad()
    def generate(self, prompt, max_new, allowed, end_ids, temperature=1.0, top_p=0.95,
                 uncond_prompt=None, cfg_scale=1.0, should_stop=None, on_token=None, time_id=None, max_time_run=4,
                 stop_after=None, lp_out=None):
        """prompt : liste d'identifiants. allowed : identifiants permis (les autres sont masqués).
        Guidage si uncond_prompt et cfg_scale > 1 : lp = lp_u + γ (lp_c − lp_u). Renvoie les nouveaux ids.
        time_id (<T>, 5 s de silence) : au plus max_time_run d'affilée (garde-fou contre le silence sans fin ;
        dans les vraies données la plus longue série dépasse rarement 3).
        stop_after = (token, n) : s'arrête juste avant le n-ième token (ex. (<T>, 2) : début de 10 s).
        lp_out : liste où ajouter la log-probabilité (modèle seul, avant température) de chaque token gardé.
        self.last_stop : raison de l'arrêt (« fin » = <E> ou fin de contexte, « tranche » = stop_after, « max », « arrêt »)."""
        dev = self.lm_head.weight.device
        dt = self.lm_head.weight.dtype
        L = self.cfg["max_seq_len"]
        max_new = min(max_new, L - len(prompt), L - len(uncond_prompt or []))
        mask = torch.full((self.cfg["vocab_size"],), float("-inf"), device=dev)
        mask[torch.as_tensor(list(allowed), device=dev)] = 0
        h, dh = self.cfg["num_attention_heads"], self.cfg["hidden_size"] // self.cfg["num_attention_heads"]
        use_cfg = uncond_prompt is not None and cfg_scale != 1

        def new_cache(n):
            return [(torch.empty(1, h, n, dh, device=dev, dtype=dt), torch.empty(1, h, n, dh, device=dev, dtype=dt))
                    for _ in self.model.encode_layers]

        def run(ids, caches, pos):
            x = self.hidden(torch.as_tensor([ids], device=dev), caches, pos)
            return F.log_softmax(self.lm_head(x[:, -1]).float()[0], -1)

        n_c = len(prompt) + max_new
        cc = new_cache(n_c)
        lp = run(prompt, cc, 0)
        pos_c = len(prompt)
        if use_cfg:
            cu = new_cache(len(uncond_prompt) + max_new)
            lpu = run(uncond_prompt, cu, 0)
            pos_u = len(uncond_prompt)
        out, run_t, seen = [], 0, 0
        self.last_stop = "max"
        for _ in range(max_new):
            s = lpu + cfg_scale * (lp - lpu) if use_cfg else lp
            s = s + mask
            if time_id is not None and run_t >= max_time_run:
                s[time_id] = float("-inf")
            s = s / temperature
            p = F.softmax(s, -1)
            sp, si = p.sort(descending=True)
            sp[(sp.cumsum(-1) - sp) > top_p] = 0
            t = int(si[torch.multinomial(sp / sp.sum(), 1)])
            if t in end_ids:
                self.last_stop = "fin"
                break
            if stop_after and t == stop_after[0]:
                seen += 1
                if seen >= stop_after[1]:
                    self.last_stop = "tranche"
                    break
            out.append(t)
            if lp_out is not None:
                lp_out.append(float(lp[t]))
            run_t = run_t + 1 if t == time_id else 0
            if on_token:
                on_token(len(out))
            if should_stop and should_stop():
                self.last_stop = "arrêt"
                break
            lp = run([t], cc, pos_c)
            pos_c += 1
            if use_cfg:
                lpu = run([t], cu, pos_u)
                pos_u += 1
        return out


def _check():
    """Compare les logits à ceux du code d'origine (trust_remote_code), avec et sans cache."""
    import sys
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    from tokenize_dataset import load_split
    from transformers import AutoModelForCausalLM
    arr, idx = load_split("aria", "val")[0]
    _, off, ln = idx[0]
    seq = torch.as_tensor(np.asarray(arr[off:off + 1024], dtype=np.int64), device="cuda")[None]
    ref = AutoModelForCausalLM.from_pretrained(ROOT / "models/aria-medium-base", trust_remote_code=True,
                                               dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        out = ref(input_ids=seq, use_cache=False)
        lr = (out.logits if hasattr(out, "logits") else out[0]).float()
    del ref
    m = AriaLM.load(ROOT / "models/aria-medium-base").eval()
    with torch.no_grad():
        lm = m(seq).float()
        # pas à pas avec cache sur les 64 derniers tokens
        h, dh = m.cfg["num_attention_heads"], m.cfg["hidden_size"] // m.cfg["num_attention_heads"]
        caches = [(torch.empty(1, h, 1024, dh, device="cuda", dtype=torch.bfloat16),
                   torch.empty(1, h, 1024, dh, device="cuda", dtype=torch.bfloat16)) for _ in m.model.encode_layers]
        x = m.hidden(seq[:, :960], caches, 0)
        steps = [m.lm_head(x[:, -1:]).float()]
        for p in range(960, 1023):
            steps.append(m.lm_head(m.hidden(seq[:, p:p + 1], caches, p)).float())
        lc = torch.cat(steps, 1)
    tgt = seq[0, 1:]
    nll = lambda lg: F.cross_entropy(lg[0, :-1], tgt).item()  # noqa: E731
    print(f"NLL origine {nll(lr):.4f} | nous {nll(lm):.4f}")
    print(f"écart max des logits (tout) {(lr - lm).abs().max().item():.3f}, moyen {(lr - lm).abs().mean().item():.4f}")
    print(f"accord argmax {(lr.argmax(-1) == lm.argmax(-1)).float().mean().item():.4f}")
    print(f"cache vs complet : écart max {(lc - lm[:, 959:1023]).abs().max().item():.3f}, "
          f"accord argmax {(lc.argmax(-1) == lm[:, 959:1023].argmax(-1)).float().mean().item():.4f}")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        _check()
