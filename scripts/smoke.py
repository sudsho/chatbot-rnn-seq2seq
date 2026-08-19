"""
Tiny-CPU offline smoke for the seq2seq chatbot.

Proves the real Encoder / Attention / Decoder / Seq2Seq stack, the masked NLL
loss, and greedy decoding all run end to end on CPU with no download and no GPU.

We build a tiny SYNTHETIC prompt->response task over a small vocab: every
response is a deterministic function of its prompt (reverse the content tokens).
A tiny model trained for a handful of steps should drive the loss down and, on a
held-out prompt, greedy-decode a sensible token sequence. This is a smoke test,
not the real chatbot: real conversational quality needs the Cornell Movie-Dialogs
corpus (see data/download.sh) plus a GPU. That path is intentionally untouched
here.

Run:
    python scripts/smoke.py
    make smoke
"""
import os
import sys
import random

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import Vocab, PAD, SOS, EOS
from src.dataset import ChatDataset, collate
from src.model import Encoder, Decoder, Seq2Seq
from src.losses import masked_nll
from src.chat import greedy


def build_synthetic_pairs():
    """Deterministic toy task: response = content words of prompt, reversed.

    Tiny closed vocab, no download. The mapping is learnable in a few steps so
    the smoke can assert the loss actually decreases.
    """
    words = ["hi", "hey", "how", "are", "you", "good", "fine", "yes", "no", "bye"]
    pairs = []
    rng = random.Random(0)
    for _ in range(48):
        n = rng.randint(2, 4)
        prompt = [rng.choice(words) for _ in range(n)]
        response = list(reversed(prompt))
        pairs.append((" ".join(prompt), " ".join(response)))
    return pairs


def main():
    torch.manual_seed(0)
    random.seed(0)
    device = "cpu"  # smoke is CPU-only by design; GPU path stays documented

    pairs = build_synthetic_pairs()
    vocab = Vocab(min_count=1).build([q for q, _ in pairs] + [a for _, a in pairs])
    pad_idx = vocab.tok2idx[PAD]
    print("synthetic pairs:", len(pairs), "| vocab size:", len(vocab))

    ds = ChatDataset(pairs, vocab, max_len=8)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=16, shuffle=True,
        collate_fn=lambda b: collate(b, pad_idx),
    )

    # tiny model: 1-layer GRU, small hidden/embed. Trains in seconds on CPU.
    enc = Encoder(len(vocab), embed=32, hidden=48, n_layers=1,
                  dropout=0.0, pad_idx=pad_idx)
    dec = Decoder(len(vocab), embed=32, hidden=48, n_layers=1,
                  dropout=0.0, attn_method="general", pad_idx=pad_idx)
    model = Seq2Seq(enc, dec,
                    sos_idx=vocab.tok2idx[SOS],
                    eos_idx=vocab.tok2idx[EOS],
                    pad_idx=pad_idx).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("tiny model params:", n_params)

    # ---- shape assertions on the real encoder/decoder ----
    batch = collate([ds[i] for i in range(4)], pad_idx)
    enc_out, enc_h = model.encoder(batch["src"], batch["src_lens"])
    B, T = batch["src"].shape
    assert enc_out.shape == (B, batch["src_lens"].max().item(), 48), enc_out.shape
    assert enc_h.shape == (1, B, 48), enc_h.shape
    logits = model(batch["src"], batch["src_lens"], batch["tgt"], teacher_forcing=1.0)
    assert logits.shape == (B, batch["tgt"].size(1) - 1, len(vocab)), logits.shape
    print("shape checks passed | enc_out", tuple(enc_out.shape),
          "| enc_h", tuple(enc_h.shape), "| logits", tuple(logits.shape))

    # ---- train a few steps, watch the loss fall ----
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    first_loss, last_loss = None, None
    for epoch in range(30):
        ep_loss, steps = 0.0, 0
        for b in loader:
            opt.zero_grad()
            out = model(b["src"], b["src_lens"], b["tgt"], teacher_forcing=0.9)
            loss = masked_nll(out, b["tgt"][:, 1:], b["mask"][:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += loss.item()
            steps += 1
        ep_loss /= max(1, steps)
        if first_loss is None:
            first_loss = ep_loss
        last_loss = ep_loss
        if epoch % 5 == 0 or epoch == 29:
            print("epoch %2d | loss %.4f" % (epoch, ep_loss))

    assert last_loss < first_loss, (first_loss, last_loss)
    print("loss decreased: %.4f -> %.4f" % (first_loss, last_loss))

    # ---- greedy-decode a held prompt ----
    model.eval()
    prompt = "how are you"
    ids = vocab.encode(prompt, add_eos=True)
    src = torch.tensor([ids], dtype=torch.long, device=device)
    src_lens = torch.tensor([len(ids)], dtype=torch.long, device=device)
    out_ids = greedy(model, src, src_lens, max_len=8)
    response = vocab.decode(out_ids)
    assert isinstance(out_ids, list) and len(out_ids) >= 1, out_ids
    print("prompt : %r" % prompt)
    print("reply  : %r  (target reverse: 'you are how')" % response)

    print("\nSMOKE OK")


if __name__ == "__main__":
    main()
