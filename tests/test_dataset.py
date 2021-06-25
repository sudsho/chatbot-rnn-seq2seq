import torch

from src.preprocess import Vocab, PAD
from src.dataset import ChatDataset, collate


def _vocab():
    return Vocab(min_count=1).build(["hi how are you", "i am fine thanks"])


def test_dataset_len_and_getitem():
    v = _vocab()
    pairs = [("hi", "i am"), ("how are you", "fine")]
    ds = ChatDataset(pairs, v)
    assert len(ds) == 2
    src, tgt = ds[0]
    assert isinstance(src, list) and isinstance(tgt, list)
    # tgt is wrapped in SOS/EOS
    assert tgt[0] == v.tok2idx["<sos>"]
    assert tgt[-1] == v.tok2idx["<eos>"]


def test_collate_pads_to_max_len():
    v = _vocab()
    pad = v.tok2idx[PAD]
    pairs = [("hi", "i am"), ("how are you", "fine")]
    ds = ChatDataset(pairs, v)
    batch = [ds[0], ds[1]]
    out = collate(batch, pad)
    assert out["src"].shape[0] == 2
    assert out["tgt"].shape[0] == 2
    # padded positions are pad_idx
    last_row = out["src"][1]
    last_pos = out["src_lens"][1].item()
    assert (last_row[last_pos:] == pad).all()


def test_collate_empty_returns_none():
    assert collate([], pad_idx=0) is None


def test_collate_mask_matches_pad():
    v = _vocab()
    pad = v.tok2idx[PAD]
    ds = ChatDataset([("hi", "i am"), ("how are you", "fine")], v)
    out = collate([ds[0], ds[1]], pad)
    assert out["mask"].shape == out["tgt"].shape
    assert (out["mask"] == (out["tgt"] != pad)).all()
