import torch

from src.model import Encoder, Decoder, Attention, Seq2Seq

torch.manual_seed(0)


def _make_seq2seq(vocab_size=20, hidden=16, embed=12, attn="dot"):
    enc = Encoder(vocab_size, embed, hidden, n_layers=1, dropout=0.0, pad_idx=0)
    dec = Decoder(vocab_size, embed, hidden, n_layers=1,
                  dropout=0.0, attn_method=attn, pad_idx=0)
    return Seq2Seq(enc, dec, sos_idx=2, eos_idx=3, pad_idx=0)


def test_encoder_shape():
    enc = Encoder(20, 12, 16, n_layers=1, dropout=0.0, pad_idx=0)
    src = torch.randint(1, 20, (2, 5))
    src_lens = torch.tensor([5, 4])
    # ensure sorted desc per pack_padded contract
    order = src_lens.argsort(descending=True)
    src, src_lens = src[order], src_lens[order]
    out, h = enc(src, src_lens)
    assert out.shape == (2, src_lens.max().item(), 16)
    assert h.shape == (1, 2, 16)


def test_attention_methods_sum_to_one():
    for method in ("dot", "general", "concat"):
        attn = Attention(hidden=8, method=method)
        h = torch.randn(2, 1, 8)
        enc_out = torch.randn(2, 4, 8)
        w = attn(h, enc_out)
        assert w.shape == (2, 1, 4)
        sums = w.sum(dim=2).squeeze(1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_attention_mask_zeros_out_pads():
    attn = Attention(hidden=8, method="dot")
    h = torch.randn(1, 1, 8)
    enc_out = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, True, False, False]])
    w = attn(h, enc_out, mask).squeeze()
    assert w[2].item() < 1e-6
    assert w[3].item() < 1e-6


def test_seq2seq_forward_logits_shape():
    model = _make_seq2seq()
    src = torch.tensor([[5, 6, 7, 0], [4, 5, 0, 0]])
    src_lens = torch.tensor([3, 2])
    # sort desc
    order = src_lens.argsort(descending=True)
    src, src_lens = src[order], src_lens[order]
    tgt = torch.tensor([[2, 7, 8, 3, 0], [2, 6, 3, 0, 0]])[order]
    logits = model(src, src_lens, tgt, teacher_forcing=1.0)
    assert logits.shape == (2, 4, 20)


def test_attention_invalid_method():
    import pytest
    with pytest.raises(ValueError):
        Attention(hidden=4, method="bogus")
