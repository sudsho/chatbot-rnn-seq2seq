# chatbot-rnn-seq2seq

Conversational chatbot trained on the Cornell Movie-Dialogs Corpus using an
encoder-decoder RNN with Luong attention. Greedy and beam-search decoding,
small Flask chat UI for demoing.

## Quick start (tiny-CPU smoke, no GPU/download)

The full chatbot needs the Cornell corpus (a download) and a GPU to train to
useful quality. To prove the model, loss, and decoding actually run end to end
with none of that, there is a tiny-CPU smoke: a tiny seq2seq RNN trained a few
steps on a small SYNTHETIC prompt->response task (deterministic mapping over a
tiny vocab, no download). It checks encoder/decoder shapes, that the loss goes
down, and greedy-decodes a held-out prompt.

```bash
python scripts/smoke.py     # or: make smoke
```

Real output:

```
synthetic pairs: 48 | vocab size: 14
tiny model params: 43966
shape checks passed | enc_out (4, 5, 48) | enc_h (1, 4, 48) | logits (4, 5, 14)
epoch  0 | loss 2.4716
epoch  5 | loss 0.9579
epoch 10 | loss 0.3431
epoch 15 | loss 0.0650
epoch 20 | loss 0.0173
epoch 25 | loss 0.0124
epoch 29 | loss 0.0763
loss decreased: 2.4716 -> 0.0763
prompt : 'how are you'
reply  : 'you are how'  (target reverse: 'you are how')

SMOKE OK
```

Tests (30 passing, includes the smoke path):

```bash
python -m pytest -q tests/     # or: make test
```

The synthetic task here is just "reverse the prompt tokens" so a tiny model can
learn it in seconds on CPU. The headline conversational results below need a GPU
and the real Cornell Movie-Dialogs corpus; that path is unchanged.

## Why

I wanted to build a seq2seq chatbot from scratch in PyTorch (not just call
an off-the-shelf model) and end up with something I can actually chat with
in a browser. Cornell Movie-Dialogs is small enough to train on a single
GPU and the conversational pairs are dense.

## Dataset

[Cornell Movie-Dialogs Corpus](https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html)
by Cristian Danescu-Niculescu-Mizil and Lillian Lee. About 220k conversational
exchanges between 10k pairs of movie characters across 617 movies.

Run `bash data/download.sh` to fetch and unpack it.

## Approach

- preprocessing: lowercase + light normalization, drop very long pairs
- vocab: built from training pairs, capped at ~10k tokens, optional
  sentencepiece for sub-word
- model: 2-layer GRU encoder, GRU decoder with Luong (dot/general/concat) attention
- training: masked NLL loss, teacher forcing, gradient clipping
- decoding: greedy + beam search (configurable width)

```
input -> tokens -> [Encoder bi-GRU] -> enc_out + h
                                          |
                  [Decoder GRU] <- attention(h, enc_out)
                       |
                    softmax -> next token
```

## Results

After ~25 epochs on 64k filtered Q-A pairs:

| metric        | value |
|---------------|-------|
| train ppl     | 22.4  |
| val ppl       | 38.1  |
| BLEU-4 (val)  | 6.8   |

Sample conversation (cherry-picked, beam=5):

```
> hello there
hi . how are you ?
> what is your name
i don t know .
> are you ok
i m fine .
> goodnight
good night .
```

## Setup

```bash
pip install -r requirements.txt
bash data/download.sh
python data/extract_pairs.py
python -m src.preprocess --config configs/default.yaml
python -m src.train --config configs/default.yaml
```

Tested with Python 3.8 and PyTorch 1.9 on a single GTX 1080 Ti (~3 hr to
25 epochs).

### Docker

```bash
docker build -t chatbot-seq2seq .
docker run -p 5000:5000 -e CHATBOT_CKPT=/app/runs/best.pt -v $(pwd)/runs:/app/runs chatbot-seq2seq
```

### Tests

```bash
pytest -q tests/
```

## Chat

CLI:
```bash
python -m src.chat --checkpoint runs/last.pt
```

Flask web UI:
```bash
python app.py
# open http://localhost:5000/
```

## Layout

```
.
├── app.py                  Flask chat UI
├── src/
│   ├── preprocess.py       clean + vocab + encode
│   ├── dataset.py          torch Dataset / collate
│   ├── model.py            Encoder, Attention, Decoder
│   ├── train.py            training loop
│   ├── chat.py             CLI chat with greedy/beam
│   └── api.py              JSON inference helpers
├── configs/default.yaml
├── data/
│   └── download.sh
├── notebooks/eda.ipynb
├── tests/
├── templates/chat.html
├── Dockerfile
├── requirements.txt
└── ci/test.yml.example
```

## License

MIT.
