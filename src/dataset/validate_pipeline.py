"""Validate the skeleton PyTorch Dataset + DataLoader pipeline.

Tasks validated:
1) Load data from data_final/
2) Ensure each file has shape (64, 33, 3)
3) Convert one sample to tensor shape (1, 64, 33, 3)
4) Create DataLoader with batch_size=4
5) Print: total samples, one sample shape, one batch shape

Run:
  python -m src.dataset.validate_pipeline
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset.skeleton_dataset import SkeletonDataset


def _check_all_files_shapes(root: Path) -> None:
    bad = []
    for p in sorted(root.rglob("*.npy")):
        if not p.is_file():
            continue
        arr = np.load(p)
        if arr.shape != (64, 33, 3):
            bad.append((str(p), arr.shape))

    if bad:
        msg = "\n".join([f"- {path}: {shape}" for path, shape in bad[:20]])
        raise ValueError(
            f"Found {len(bad)} file(s) not shaped (64,33,3). Examples:\n{msg}"
        )


def main() -> None:
    root = Path("data_final")
    if not root.exists():
        raise FileNotFoundError(f"Missing folder: {root.resolve()}")

    # (2) Validate on-disk shapes
    _check_all_files_shapes(root)

    # (1) Load dataset
    ds = SkeletonDataset(root)

    # (5) total samples
    print("total samples:", len(ds))

    # (3) one sample -> (1,64,33,3)
    x, y = ds[0]
    x1 = x.unsqueeze(0)
    print("one sample shape:", tuple(x1.shape), "label:", y)

    # (4) DataLoader
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    xb, yb = next(iter(dl))
    print("one batch shape:", tuple(xb.shape), "labels shape:", tuple(yb.shape))


if __name__ == "__main__":
    main()
