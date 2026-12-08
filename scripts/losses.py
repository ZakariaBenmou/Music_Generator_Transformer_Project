"""Pertes d'entraînement (fusionnées Liger : les logits ne sont jamais matérialisés).

make_loss(model, abs_to_qwen, midi_only=False) renvoie f(x) -> perte moyenne.

midi_only=True : pour les cibles MIDI (tokens MIDI et </midi>), la softmax est
restreinte à S = tokens MIDI + </midi> + <|endoftext|> (~2 700 lignes au lieu
de 251 k) ; les autres cibles (texte, en-têtes, <midi>) gardent la softmax
complète. La tête de sortie coûte alors ~90 fois moins sur la musique.
Contrepartie : le modèle n'apprend plus à repousser les tokens texte dans un
contexte MIDI, d'où le masque OnlyAllowed obligatoire à la génération.
"""

import numpy as np
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss


def make_loss(model, abs_to_qwen, midi_only=False, tok=None):
    full = LigerFusedLinearCrossEntropyLoss(reduction="sum")
    W = lambda: model.lm_head.weight  # noqa: E731

    if not midi_only:
        def f(x):
            h = model.model(input_ids=x).last_hidden_state[:, :-1].reshape(-1, model.config.hidden_size)
            y = x[:, 1:].reshape(-1)
            return full(W(), h, y) / y.numel()
        return f

    midi = np.sort(abs_to_qwen[abs_to_qwen >= 0]).astype(np.int64)
    first_new = int(midi.min())
    # </midi> et <|endoftext|> : déduits du vocabulaire si tok est fourni
    if tok is not None:
        close, eos = tok.convert_tokens_to_ids("</midi>"), tok.eos_token_id
    else:
        close, eos = int(midi.max()) + 2, 248044  # </midi> suit <midi>, juste après les tokens MIDI
    S = torch.tensor(np.concatenate([midi, [close, eos]]), device="cuda")
    pos = torch.full((model.get_input_embeddings().weight.shape[0],), -1, dtype=torch.long, device="cuda")
    pos[S] = torch.arange(len(S), device="cuda")
    is_midi_target = torch.zeros_like(pos, dtype=torch.bool)
    is_midi_target[S[:-1]] = True  # tokens MIDI + </midi> (pas eos)
    restricted = LigerFusedLinearCrossEntropyLoss(reduction="sum")

    def f(x):
        h = model.model(input_ids=x).last_hidden_state[:, :-1].reshape(-1, model.config.hidden_size)
        y = x[:, 1:].reshape(-1)
        m = is_midi_target[y]
        loss = restricted(W()[S], h[m], pos[y[m]])
        if (~m).any():
            loss = loss + full(W(), h[~m], y[~m])
        return loss / y.numel()

    f.first_new = first_new
    return f
