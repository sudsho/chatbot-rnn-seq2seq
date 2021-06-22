"""
torch Dataset for the chatbot pairs.
"""
import json

import torch
from torch.utils.data import Dataset

from .preprocess import Vocab, PAD, SOS, EOS


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        return Vocab.from_json(json.load(f))


def load_pairs(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for row in f:
            row = row.rstrip("\n")
            if "\t" not in row:
                continue
            q, a = row.split("\t", 1)
            out.append((q, a))
    return out


class ChatDataset(Dataset):
    def __init__(self, pairs, vocab, max_len=12):
        self.pairs = pairs
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        q, a = self.pairs[idx]
        src = self.vocab.encode(q, add_eos=True)
        tgt = self.vocab.encode(a, add_sos=True, add_eos=True)
        return src, tgt


def collate(batch, pad_idx):
    # sort by source length (desc) for pack_padded_sequence
    batch = sorted(batch, key=lambda x: len(x[0]), reverse=True)
    if not batch:
        return None
    src_lens = [len(s) for s, _ in batch]
    tgt_lens = [len(t) for _, t in batch]
    max_s, max_t = max(src_lens), max(tgt_lens)

    src = torch.full((len(batch), max_s), pad_idx, dtype=torch.long)
    tgt = torch.full((len(batch), max_t), pad_idx, dtype=torch.long)

    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    mask = (tgt != pad_idx)
    return {
        "src": src,
        "src_lens": torch.tensor(src_lens, dtype=torch.long),
        "tgt": tgt,
        "tgt_lens": torch.tensor(tgt_lens, dtype=torch.long),
        "mask": mask,
    }
