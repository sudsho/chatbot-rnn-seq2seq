import pytest

from src.preprocess import (
    Vocab, normalize, tokenize, filter_pair, PAD, SOS, EOS, UNK,
)


def test_normalize_lowers_and_strips_punct():
    assert normalize("Hello, world!") == "hello world !"


def test_normalize_handles_unicode():
    assert normalize("Cafe!") == "cafe !"


def test_tokenize_splits_on_space():
    assert tokenize("a b c") == ["a", "b", "c"]


def test_vocab_build_min_count():
    sents = ["a b c", "a b d", "a", "a"]
    v = Vocab(min_count=2).build(sents)
    # specials always present
    for tok in [PAD, SOS, EOS, UNK]:
        assert tok in v.tok2idx
    assert "a" in v.tok2idx
    assert "b" in v.tok2idx
    # 'c' and 'd' appear only once
    assert "c" not in v.tok2idx
    assert "d" not in v.tok2idx


def test_vocab_size_cap():
    sents = ["x " * 50, "y " * 30, "z " * 10, "w " * 5]
    # specials (4) + at most 2 tokens
    v = Vocab(min_count=1, vocab_size=6).build(sents)
    assert len(v) == 6


def test_encode_decode_roundtrip():
    v = Vocab(min_count=1).build(["hello world"])
    ids = v.encode("hello world", add_sos=True, add_eos=True)
    assert ids[0] == v.tok2idx[SOS]
    assert ids[-1] == v.tok2idx[EOS]
    out = v.decode(ids)
    assert out == "hello world"


def test_encode_unk_for_missing():
    v = Vocab(min_count=1).build(["hello"])
    ids = v.encode("hello world")
    assert ids[1] == v.tok2idx[UNK]


def test_filter_pair_length():
    assert filter_pair("hi there", "hello", max_len=4)
    assert not filter_pair("a b c d e f", "x", max_len=4)
    assert not filter_pair("", "x", max_len=4)
