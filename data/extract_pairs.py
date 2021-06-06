"""
Pull Q-A pairs out of the raw Cornell corpus.

The corpus has two relevant files:
  - movie_lines.txt        (line_id +SEP+ char_id +SEP+ movie_id +SEP+ char_name +SEP+ text)
  - movie_conversations.txt (char1 +SEP+ char2 +SEP+ movie +SEP+ ['L1','L2',...])

We turn it into a flat tsv of (utterance, response) pairs.
"""
import os
import sys
import ast
import argparse


SEP = " +++$+++ "


def load_lines(path):
    lines = {}
    with open(path, "r", encoding="iso-8859-1") as f:
        for row in f:
            parts = row.split(SEP)
            if len(parts) == 5:
                lines[parts[0]] = parts[4].strip()
    return lines


def load_convos(path):
    convos = []
    with open(path, "r", encoding="iso-8859-1") as f:
        for row in f:
            parts = row.split(SEP)
            if len(parts) == 4:
                ids = ast.literal_eval(parts[3].strip())
                convos.append(ids)
    return convos


def make_pairs(lines, convos):
    pairs = []
    for ids in convos:
        for i in range(len(ids) - 1):
            q = lines.get(ids[i], "").strip()
            a = lines.get(ids[i + 1], "").strip()
            if q and a:
                pairs.append((q, a))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/cornell")
    ap.add_argument("--out", default="data/processed/pairs.tsv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lines = load_lines(os.path.join(args.raw, "movie_lines.txt"))
    convos = load_convos(os.path.join(args.raw, "movie_conversations.txt"))
    pairs = make_pairs(lines, convos)

    with open(args.out, "w", encoding="utf-8") as f:
        for q, a in pairs:
            q = q.replace("\t", " ").replace("\n", " ")
            a = a.replace("\t", " ").replace("\n", " ")
            f.write(q + "\t" + a + "\n")
    print("wrote", len(pairs), "pairs to", args.out)


if __name__ == "__main__":
    main()
