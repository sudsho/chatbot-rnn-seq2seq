"""
CLI chat loop. Usage:
    python -m src.chat --checkpoint runs/best.pt
    python -m src.chat --checkpoint runs/best.pt --beam 5
"""
import argparse

import torch

from .preprocess import Vocab, normalize, PAD, SOS, EOS
from .model import Encoder, Decoder, Seq2Seq


def build_from_ckpt(ckpt, device):
    cfg = ckpt["config"]
    vocab = Vocab.from_json(ckpt["vocab"])
    pad_idx = vocab.tok2idx[PAD]
    sos_idx = vocab.tok2idx[SOS]
    eos_idx = vocab.tok2idx[EOS]
    enc = Encoder(
        len(vocab),
        cfg["model"]["embed"], cfg["model"]["hidden"],
        n_layers=cfg["model"]["enc_layers"],
        dropout=cfg["model"]["dropout"], pad_idx=pad_idx,
    )
    dec = Decoder(
        len(vocab),
        cfg["model"]["embed"], cfg["model"]["hidden"],
        n_layers=cfg["model"]["dec_layers"],
        dropout=cfg["model"]["dropout"],
        attn_method=cfg["model"]["attn"], pad_idx=pad_idx,
    )
    model = Seq2Seq(enc, dec, sos_idx, eos_idx, pad_idx).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, vocab, cfg


def encode_input(text, vocab, device):
    ids = vocab.encode(normalize(text), add_eos=True)
    src = torch.tensor([ids], dtype=torch.long, device=device)
    src_lens = torch.tensor([len(ids)], dtype=torch.long, device=device)
    return src, src_lens


def greedy(model, src, src_lens, max_len):
    device = src.device
    with torch.no_grad():
        enc_out, enc_h = model.encoder(src, src_lens)
        h = enc_h
        prev = torch.tensor([[model.sos_idx]], dtype=torch.long, device=device)
        out_ids = []
        src_mask = (src != model.pad_idx)
        for _ in range(max_len):
            logits, h, _ = model.decoder(prev, h, enc_out, src_mask)
            tok = logits.argmax(dim=1).item()
            if tok == model.eos_idx:
                break
            out_ids.append(tok)
            prev = torch.tensor([[tok]], dtype=torch.long, device=device)
    return out_ids


def beam_search(model, src, src_lens, max_len, beam=5):
    """A simple length-normalized beam search."""
    device = src.device
    with torch.no_grad():
        enc_out, enc_h = model.encoder(src, src_lens)
        src_mask = (src != model.pad_idx)

        # each beam: (token_ids, logp, hidden)
        beams = [([model.sos_idx], 0.0, enc_h)]
        finished = []

        for _ in range(max_len):
            cands = []
            for tokens, logp, h in beams:
                if tokens[-1] == model.eos_idx:
                    finished.append((tokens, logp))
                    continue
                prev = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
                logits, h_new, _ = model.decoder(prev, h, enc_out, src_mask)
                log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
                topk_lp, topk_id = log_probs.topk(beam)
                for k in range(beam):
                    cand_tokens = tokens + [topk_id[k].item()]
                    cand_logp = logp + topk_lp[k].item()
                    cands.append((cand_tokens, cand_logp, h_new))
            if not cands:
                break
            # length-normalized score
            cands.sort(key=lambda x: x[1] / max(1, len(x[0]) - 1), reverse=True)
            beams = cands[:beam]
            if all(b[0][-1] == model.eos_idx for b in beams):
                finished.extend([(t, lp) for t, lp, _ in beams])
                break

        finished.extend([(t, lp) for t, lp, _ in beams])
        finished.sort(key=lambda x: x[1] / max(1, len(x[0]) - 1), reverse=True)
        best_tokens = finished[0][0]
        # strip SOS / EOS
        out = [t for t in best_tokens
               if t not in (model.sos_idx, model.eos_idx, model.pad_idx)]
        return out


def reply(model, vocab, text, device, beam=1, max_len=12):
    src, src_lens = encode_input(text, vocab, device)
    if beam <= 1:
        ids = greedy(model, src, src_lens, max_len)
    else:
        ids = beam_search(model, src, src_lens, max_len, beam=beam)
    return vocab.decode(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model, vocab, cfg = build_from_ckpt(ckpt, args.device)
    print("model loaded. type 'quit' to exit.")

    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in ("quit", "exit"):
            break
        try:
            out = reply(model, vocab, text, args.device,
                        beam=args.beam, max_len=args.max_len)
        except Exception as e:
            print("err:", e)
            continue
        print(out)


if __name__ == "__main__":
    main()
