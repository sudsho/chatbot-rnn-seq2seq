"""
optional: train a sentencepiece model on the cleaned utterances.
not used by default (we use a word vocab) but kept around for experiments.
"""
import os
import argparse

import sentencepiece as spm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/clean_pairs.tsv")
    ap.add_argument("--prefix", default="data/processed/spm")
    ap.add_argument("--vocab-size", type=int, default=8000)
    args = ap.parse_args()

    # flatten the tsv into a single utterance-per-line file
    flat = args.prefix + "_utts.txt"
    with open(args.input, "r", encoding="utf-8") as f, open(flat, "w", encoding="utf-8") as out:
        for row in f:
            parts = row.rstrip("\n").split("\t")
            for p in parts:
                if p:
                    out.write(p + "\n")

    spm.SentencePieceTrainer.Train(
        input=flat,
        model_prefix=args.prefix,
        vocab_size=args.vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    )
    print("done. model at", args.prefix + ".model")


if __name__ == "__main__":
    main()
