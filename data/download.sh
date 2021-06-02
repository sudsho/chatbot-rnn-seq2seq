#!/usr/bin/env bash
# fetch the Cornell Movie-Dialogs Corpus into data/raw
set -e

ROOT="$(cd "$(dirname "$0")"/.. && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"

URL="http://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip"
ZIP="$RAW/corpus.zip"

if [ ! -f "$ZIP" ]; then
    echo "downloading from $URL"
    curl -sSL "$URL" -o "$ZIP"
fi

cd "$RAW"
unzip -o corpus.zip > /dev/null
# the zip contains a "cornell movie-dialogs corpus" folder with spaces;
# rename for sanity.
if [ -d "cornell movie-dialogs corpus" ]; then
    rm -rf cornell
    mv "cornell movie-dialogs corpus" cornell
fi

echo "done. files at $RAW/cornell"
ls "$RAW/cornell" | head
