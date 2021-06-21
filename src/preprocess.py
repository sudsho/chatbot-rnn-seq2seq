"""
clean utterances + build vocabulary + encode pairs to ids.
"""
import os
import re
import json
import argparse
import unicodedata
from collections import Counter

import yaml


PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL = [PAD, SOS, EOS, UNK]


def unicode_to_ascii(s):
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def normalize(text):
    text = unicode_to_ascii(text.lower().strip())
    # space out punctuation
    text = re.sub(r"([.!?])", r" \1", text)
    text = re.sub(r"[^a-zA-Z.!?']+", r" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(s):
    return s.split()


class Vocab:
    def __init__(self, min_count=3, vocab_size=None):
        self.min_count = min_count
        self.vocab_size = vocab_size
        self.tok2idx = {}
        self.idx2tok = []

    def build(self, sentences):
        counter = Counter()
        for s in sentences:
            counter.update(tokenize(s))
        # keep tokens >= min_count, sorted by freq desc then token (stable)
        ranked = sorted(
            (t for t, c in counter.items() if c >= self.min_count),
            key=lambda t: (-counter[t], t),
        )
        if self.vocab_size:
            limit = max(0, self.vocab_size - len(SPECIAL))
            ranked = ranked[:limit]
        self.idx2tok = list(SPECIAL) + ranked
        self.tok2idx = {t: i for i, t in enumerate(self.idx2tok)}
        return self

    def __len__(self):
        return len(self.idx2tok)

    def encode(self, sent, add_sos=False, add_eos=False):
        ids = [self.tok2idx.get(t, self.tok2idx[UNK]) for t in tokenize(sent)]
        if add_sos:
            ids = [self.tok2idx[SOS]] + ids
        if add_eos:
            ids = ids + [self.tok2idx[EOS]]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            t = self.idx2tok[i]
            if t == EOS:
                break
            if t in (PAD, SOS):
                continue
            out.append(t)
        return " ".join(out)

    def to_json(self):
        return {"min_count": self.min_count, "tokens": self.idx2tok}

    @classmethod
    def from_json(cls, payload):
        v = cls(min_count=payload.get("min_count", 1))
        v.idx2tok = list(payload["tokens"])
        v.tok2idx = {t: i for i, t in enumerate(v.idx2tok)}
        return v


def filter_pair(q, a, max_len):
    qt = tokenize(q)
    at = tokenize(a)
    return 1 <= len(qt) <= max_len and 1 <= len(at) <= max_len


def load_pairs(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for row in f:
            row = row.rstrip("\n")
            if "\t" not in row:
                continue
            q, a = row.split("\t", 1)
            pairs.append((q, a))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pairs_in = "data/processed/pairs.tsv"
    pairs = load_pairs(pairs_in)
    print("raw pairs:", len(pairs))

    cleaned = []
    for q, a in pairs:
        q2 = normalize(q)
        a2 = normalize(a)
        if filter_pair(q2, a2, cfg["data"]["max_len"]):
            cleaned.append((q2, a2))
    print("kept:", len(cleaned))

    vocab = Vocab(
        min_count=cfg["data"]["min_count"],
        vocab_size=cfg["model"]["vocab_size"],
    )
    sents = [q for q, _ in cleaned] + [a for _, a in cleaned]
    vocab.build(sents)
    print("vocab size:", len(vocab))

    out_dir = cfg["data"]["processed_dir"]
    os.makedirs(out_dir, exist_ok=True)

    with open(cfg["data"]["vocab_file"], "w", encoding="utf-8") as f:
        json.dump(vocab.to_json(), f)

    with open(os.path.join(out_dir, "clean_pairs.tsv"), "w", encoding="utf-8") as f:
        for q, a in cleaned:
            f.write(q + "\t" + a + "\n")

    print("wrote vocab + clean pairs to", out_dir)


if __name__ == "__main__":
    main()
