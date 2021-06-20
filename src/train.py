"""
training entrypoint. usage:

    python -m src.train --config configs/default.yaml
"""
import os
import math
import json
import time
import random
import argparse

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

try:
    import mlflow
    HAVE_MLFLOW = True
except Exception:
    HAVE_MLFLOW = False

from .preprocess import PAD, SOS, EOS
from .dataset import ChatDataset, collate, load_pairs, load_vocab
from .model import Encoder, Decoder, Seq2Seq
from .losses import masked_nll


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg, vocab):
    pad_idx = vocab.tok2idx[PAD]
    sos_idx = vocab.tok2idx[SOS]
    eos_idx = vocab.tok2idx[EOS]

    enc = Encoder(
        vocab_size=len(vocab),
        embed=cfg["model"]["embed"],
        hidden=cfg["model"]["hidden"],
        n_layers=cfg["model"]["enc_layers"],
        dropout=cfg["model"]["dropout"],
        pad_idx=pad_idx,
    )
    dec = Decoder(
        vocab_size=len(vocab),
        embed=cfg["model"]["embed"],
        hidden=cfg["model"]["hidden"],
        n_layers=cfg["model"]["dec_layers"],
        dropout=cfg["model"]["dropout"],
        attn_method=cfg["model"]["attn"],
        pad_idx=pad_idx,
    )
    return Seq2Seq(enc, dec, sos_idx, eos_idx, pad_idx)


def run_epoch(model, loader, opt, pad_idx, clip, teacher_forcing, device):
    model.train()
    total_loss, total_steps = 0.0, 0
    for batch in loader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        src_lens = batch["src_lens"].to(device)
        mask = batch["mask"].to(device)

        opt.zero_grad()
        logits = model(src, src_lens, tgt, teacher_forcing=teacher_forcing)
        # align: tgt[:, 1:] is what we predict (we feed SOS, predict from t=1)
        loss = masked_nll(logits, tgt[:, 1:], mask[:, 1:])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        total_loss += loss.item()
        total_steps += 1
    return total_loss / max(1, total_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["train"]["seed"])
    device = cfg["train"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("cuda not available, falling back to cpu")
        device = "cpu"

    vocab = load_vocab(cfg["data"]["vocab_file"])
    pairs = load_pairs(os.path.join(cfg["data"]["processed_dir"], "clean_pairs.tsv"))
    print("loaded", len(pairs), "pairs and vocab of size", len(vocab))

    ds = ChatDataset(pairs, vocab, max_len=cfg["data"]["max_len"])
    n_val = max(1, int(0.05 * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])

    pad_idx = vocab.tok2idx[PAD]
    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
        collate_fn=lambda b: collate(b, pad_idx),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
        collate_fn=lambda b: collate(b, pad_idx),
    )

    model = build_model(cfg, vocab).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    # halve lr if val loss plateaus
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2,
    )

    out_dir = cfg["train"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    if HAVE_MLFLOW:
        mlflow.set_experiment("chatbot-seq2seq")
        mlflow.start_run()
        mlflow.log_params({
            "hidden": cfg["model"]["hidden"],
            "embed": cfg["model"]["embed"],
            "lr": cfg["train"]["lr"],
            "batch": cfg["train"]["batch_size"],
        })

    best_val = float("inf")
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        train_loss = run_epoch(
            model, train_loader, opt,
            pad_idx, cfg["train"]["clip"],
            cfg["train"]["teacher_forcing"], device,
        )
        # evaluate
        model.eval()
        with torch.no_grad():
            v_total, v_steps = 0.0, 0
            for batch in val_loader:
                src = batch["src"].to(device)
                tgt = batch["tgt"].to(device)
                src_lens = batch["src_lens"].to(device)
                mask = batch["mask"].to(device)
                logits = model(src, src_lens, tgt, teacher_forcing=1.0)
                v_total += masked_nll(logits, tgt[:, 1:], mask[:, 1:]).item()
                v_steps += 1
            val_loss = v_total / max(1, v_steps)

        ppl = math.exp(min(val_loss, 20))
        print(
            "epoch %d | train %.3f | val %.3f | ppl %.1f | %.1fs"
            % (epoch, train_loss, val_loss, ppl, time.time() - t0)
        )

        if HAVE_MLFLOW:
            mlflow.log_metrics(
                {"train_loss": train_loss, "val_loss": val_loss, "ppl": ppl},
                step=epoch,
            )

        sched.step(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "model": model.state_dict(),
                "config": cfg,
                "vocab": vocab.to_json(),
            }
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))
        # always save last
        torch.save(
            {"model": model.state_dict(), "config": cfg, "vocab": vocab.to_json()},
            os.path.join(out_dir, "last.pt"),
        )

    if HAVE_MLFLOW:
        mlflow.end_run()


if __name__ == "__main__":
    main()
