"""Vérifie le modèle au vocabulaire élargi (sortie de build_midi_vocab.py).

1. Conversion AbsTokenizer -> Qwen -> texte -> Qwen : identique (tokens atomiques).
2. Le texte tient encore (génération gloutonne).
3. Perte sur de vraies séquences MIDI de validation, passe avant + arrière.
4. Chaîne inverse Qwen -> AbsTokenizer -> MIDI (sur une séquence réelle).

Usage : venv/bin/python scripts/check_midi_model.py [--model models/qwen35-midi-init]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from ariautils.tokenizer import AbsTokenizer
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from tokenize_dataset import load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen35-midi-init")
    ap.add_argument("--seq", type=int, default=4096)
    a = ap.parse_args()
    mdir = ROOT / a.model

    tok = AutoTokenizer.from_pretrained(mdir)
    abs_to_qwen = np.load(mdir / "abs_to_qwen.npy")
    qwen_to_abs = {int(q): i for i, q in enumerate(abs_to_qwen) if q >= 0}
    T = AbsTokenizer()

    # Séquences réelles (validation Aria)
    chunks = load_split("aria", "val")
    assert chunks, "pas de données tokenisées pour aria/val"
    mm, idx = chunks[0]
    docs = [np.asarray(mm[o:o + l]) for _, o, l in idx[:8]]
    q_docs = [abs_to_qwen[d.astype(np.int64)] for d in docs]
    assert all((q >= 0).all() for q in q_docs), "token AbsTokenizer non couvert"

    # 1. aller-retour texte
    ok = 0
    for q in q_docs:
        text = "<midi>" + tok.decode(q[:2000].tolist()) + "</midi>"
        back = tok(text, add_special_tokens=False)["input_ids"]
        ok += back[1:-1] == q[:2000].tolist()
    print(f"1. Aller-retour texte : {ok}/{len(q_docs)} identiques ; exemple : {text[6:120]}…")

    # 2. texte
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    with torch.no_grad():
        ids = tok("The piano sonata in C major was composed by", return_tensors="pt").to("cuda")
        out = model.generate(**ids, max_new_tokens=12, do_sample=False)
    print("2. Texte :", repr(tok.decode(out[0])))

    # 3. perte sur du MIDI réel
    seq = np.concatenate([np.concatenate([[tok.convert_tokens_to_ids("<midi>")], q,
                                          [tok.convert_tokens_to_ids("</midi>")]]) for q in q_docs])
    x = torch.tensor(seq[: a.seq], device="cuda").unsqueeze(0)
    loss_fn = LigerFusedLinearCrossEntropyLoss()
    model.train()
    model.gradient_checkpointing_enable()
    hidden = model.model(input_ids=x).last_hidden_state
    loss = loss_fn(model.lm_head.weight, hidden[0, :-1], x[0, 1:])
    loss.backward()
    gnew = model.get_input_embeddings().weight.grad[len(tok) - 2982:len(tok)].norm().item()
    print(f"3. Perte MIDI initiale : {loss.item():.3f} (uniforme sur 2 674 tokens MIDI = "
          f"{np.log(2674):.3f}) ; norme du gradient des nouveaux embeddings : {gnew:.3f}")

    # 4. chaîne inverse
    back_abs = [qwen_to_abs[int(t)] for t in q_docs[0]]
    md = T.detokenize(T.decode(back_abs))
    n_in = sum(1 for t in T.decode(docs[0].tolist()) if isinstance(t, tuple) and t[0] == "piano")
    print(f"4. Qwen -> MIDI : {len(md.note_msgs)} notes reconstruites (attendu {n_in})")


if __name__ == "__main__":
    main()
