import os
import json
import tempfile

import pytest
import torch

from src.preprocess import Vocab, PAD, SOS, EOS
from src.model import Encoder, Decoder, Seq2Seq
from src.chat import build_from_ckpt, reply, greedy, beam_search


def _tiny_ckpt(tmp_path):
    sents = ["hi how are you", "i am fine thanks", "good night", "good morning"]
    vocab = Vocab(min_count=1).build(sents)
    cfg = {
        "model": {"embed": 8, "hidden": 8, "enc_layers": 1,
                  "dec_layers": 1, "dropout": 0.0, "attn": "dot",
                  "vocab_size": len(vocab)},
        "train": {}, "data": {}, "decode": {"max_len": 6, "beam": 3},
    }
    pad = vocab.tok2idx[PAD]
    sos = vocab.tok2idx[SOS]
    eos = vocab.tok2idx[EOS]
    enc = Encoder(len(vocab), 8, 8, n_layers=1, dropout=0.0, pad_idx=pad)
    dec = Decoder(len(vocab), 8, 8, n_layers=1, dropout=0.0,
                  attn_method="dot", pad_idx=pad)
    model = Seq2Seq(enc, dec, sos, eos, pad)
    ckpt = {"model": model.state_dict(), "config": cfg, "vocab": vocab.to_json()}
    p = tmp_path / "ckpt.pt"
    torch.save(ckpt, str(p))
    return str(p)


def test_build_from_ckpt(tmp_path):
    p = _tiny_ckpt(tmp_path)
    ckpt = torch.load(p, map_location="cpu")
    model, vocab, cfg = build_from_ckpt(ckpt, "cpu")
    assert model is not None
    assert len(vocab) > 4


def test_greedy_returns_list(tmp_path):
    p = _tiny_ckpt(tmp_path)
    ckpt = torch.load(p, map_location="cpu")
    model, vocab, _ = build_from_ckpt(ckpt, "cpu")
    src = torch.tensor([vocab.encode("hi", add_eos=True)], dtype=torch.long)
    src_lens = torch.tensor([src.size(1)])
    out = greedy(model, src, src_lens, max_len=4)
    assert isinstance(out, list)


def test_beam_returns_list(tmp_path):
    p = _tiny_ckpt(tmp_path)
    ckpt = torch.load(p, map_location="cpu")
    model, vocab, _ = build_from_ckpt(ckpt, "cpu")
    src = torch.tensor([vocab.encode("hi", add_eos=True)], dtype=torch.long)
    src_lens = torch.tensor([src.size(1)])
    out = beam_search(model, src, src_lens, max_len=4, beam=3)
    assert isinstance(out, list)


def test_reply_smoke(tmp_path):
    p = _tiny_ckpt(tmp_path)
    ckpt = torch.load(p, map_location="cpu")
    model, vocab, _ = build_from_ckpt(ckpt, "cpu")
    out = reply(model, vocab, "hello", "cpu", beam=1, max_len=4)
    assert isinstance(out, str)
