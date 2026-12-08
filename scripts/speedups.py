"""Accélérations optionnelles pour Qwen3.5 (entraînement et prompts longs).

patch_fla_conv() : remplace la convolution causale de repli de transformers
(F.conv1d PyTorch, utilisée car causal-conv1d ne compile pas sans nvcc) par le
noyau Triton de flash-linear-attention. Ne touche pas au décodage pas à pas
(causal_conv1d_update), ni au cas avec cache (prompt de génération).
"""

import torch


def patch_fla_conv():
    from fla.modules.causal_conv1d import causal_conv1d
    import transformers.models.qwen3_5.modeling_qwen3_5 as m

    torch_fallback = m.causal_conv1d_fn

    def fla_conv(hidden_states, weight, bias=None, activation=None, **kwargs):
        # transformers : x [B, D, T] -> [B, D, T] ; fla : x [B, T, D] -> ([B, T, D], état)
        y, _ = causal_conv1d(hidden_states.transpose(1, 2), weight=weight, bias=bias,
                             activation=activation, backend="triton")
        return y.transpose(1, 2)

    m.causal_conv1d_fn = fla_conv
    return torch_fallback
