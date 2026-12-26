"""Train the LSTM with validation, learning-rate scheduling and early stopping."""
import argparse
import pickle
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import config
from model import MusicLSTM


class Windows(Dataset):
    def __init__(self, pieces, seq_len):
        self.seq_len = seq_len
        self.data = [(torch.tensor(p["ids"]), p["genre"]) for p in pieces]
        self.index = [(i, s) for i, (ids, _) in enumerate(self.data)
                      for s in range(0, max(1, len(ids) - seq_len), config.STRIDE)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n):
        i, start = self.index[n]
        ids, genre = self.data[i]
        chunk = ids[start:start + self.seq_len + 1]
        x, y = chunk[:-1], chunk[1:]
        pad = self.seq_len - len(x)
        if pad:                                   # short piece: pad and ignore in loss
            x = torch.cat([x, torch.zeros(pad, 3, dtype=torch.long)])
            y = torch.cat([y, torch.full((pad, 3), -100)])
        return x, y, genre


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_fn = nn.CrossEntropyLoss()
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, genre in loader:
            x, y, genre = x.to(device), y.to(device), genre.to(device)
            logits, _ = model(x, genre)
            loss = sum(loss_fn(l.flatten(0, 1), y[..., i].flatten())
                       for i, l in enumerate(logits))
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(x)
    return total / len(loader.dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch", type=int, default=config.BATCH)
    args = ap.parse_args()

    random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(config.DATA_FILE, "rb") as fh:
        data = pickle.load(fh)
    sizes = {k: len(v) for k, v in data["vocab"].items()}
    model = MusicLSTM(sizes, len(data["genres"])).to(device)

    train_dl = DataLoader(Windows(data["train"], config.SEQ_LEN), args.batch, shuffle=True)
    val_dl = DataLoader(Windows(data["val"], config.SEQ_LEN), args.batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    best, bad = float("inf"), 0
    config.CKPT_FILE.parent.mkdir(exist_ok=True)
    print(f"Training on {device}: {len(train_dl.dataset)} windows")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, device, optimizer)
        va = run_epoch(model, val_dl, device)
        scheduler.step(va)
        print(f"epoch {epoch:3d} | train {tr:.3f} | val {va:.3f}", flush=True)
        if va < best:
            best, bad = va, 0
            # seed sequences are saved so generation only needs this one file
            seeds = [{"genre": p["genre"], "ids": p["ids"][:config.SEQ_LEN]}
                     for p in data["train"]]
            torch.save({"state": model.state_dict(), "vocab": data["vocab"],
                        "genres": data["genres"], "seeds": seeds}, config.CKPT_FILE)
        else:
            bad += 1
            if bad >= config.PATIENCE:
                print("Early stopping.")
                break
    print(f"Best validation loss {best:.3f} -> {config.CKPT_FILE}")


if __name__ == "__main__":
    main()
