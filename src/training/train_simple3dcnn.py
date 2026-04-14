"""Train Simple3DCNN on skeleton .npy data.

Assumes data_final/ contains:
  data_final/benchpress/*.npy
  data_final/deadlift/*.npy
  data_final/squat/*.npy

Each file should be (64, 33, 3).

Runs a simple train/val split and prints loss + accuracy.

Usage:
  python -m src.training.train_simple3dcnn

Optional args:
  --data-root data_final
  --epochs 10
  --batch-size 4
  --lr 1e-3
  --seed 42
  --num-workers 0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.dataset.skeleton_dataset import SkeletonDataset
from src.models.simple_3d_cnn import Simple3DCNN


@dataclass
class EpochStats:
    loss: float
    acc: float


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()


@torch.no_grad()
def run_eval(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochStats:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        # Dataset returns (64,33,3); model needs (N,1,64,33,3)
        x = x.unsqueeze(1).to(device)  # add channel dim
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total += bs

    return EpochStats(loss=total_loss / max(total, 1), acc=total_correct / max(total, 1))


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> EpochStats:
    model.train()

    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.unsqueeze(1).to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total += bs

    return EpochStats(loss=total_loss / max(total, 1), acc=total_correct / max(total, 1))


def train(
    *,
    data_root: str = "data_final",
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 1e-3,
    seed: int = 42,
    num_workers: int = 0,
    val_split: float = 0.2,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    ds = SkeletonDataset(data_root)
    n = len(ds)

    # Deterministic split
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = max(1, int(n * val_split))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = Simple3DCNN(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"total samples: {n} | train: {len(train_ds)} | val: {len(val_ds)}")

    for epoch in range(1, epochs + 1):
        tr = run_train_epoch(model, train_loader, criterion, optimizer, device)
        va = run_eval(model, val_loader, criterion, device)

        print(
            f"epoch {epoch:02d}/{epochs} | "
            f"train loss {tr.loss:.4f} acc {tr.acc:.4f} | "
            f"val loss {va.loss:.4f} acc {va.acc:.4f}"
        )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Simple3DCNN")
    p.add_argument("--data-root", default="data_final")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--val-split", type=float, default=0.2)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    train(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        num_workers=args.num_workers,
        val_split=args.val_split,
    )


if __name__ == "__main__":
    main()
