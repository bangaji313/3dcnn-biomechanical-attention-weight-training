"""PyTorch Dataset for skeleton-based action recognition.

Expected folder structure:
  root/
    squat/        (*.npy)
    deadlift/     (*.npy)
    benchpress/   (*.npy)

Each .npy file should contain a sequence shaped (T, 33, 3).
This dataset returns:
  - x: torch.FloatTensor with shape (64, 33, 3)
  - y: int label

Label mapping (required):
  squat = 0
  deadlift = 1
  benchpress = 2

If a file is not already length-64, we automatically apply preprocess_skeleton().
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.skeleton_preprocess import preprocess_skeleton


_LABELS: Dict[str, int] = {
    "squat": 0,
    "deadlift": 1,
    "benchpress": 2,
}


@dataclass(frozen=True)
class _Sample:
    path: Path
    label: int


class SkeletonDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        *,
        classes: Sequence[str] = ("squat", "deadlift", "benchpress"),
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        strict_shape: bool = True,
    ) -> None:
        """Create dataset.

        Args:
            root: Root folder containing class subfolders.
            classes: Subfolders to include and their implicit label mapping.
            transform: Optional numpy->numpy transform applied after preprocessing.
            strict_shape: If True, raises if output isn't (64,33,3).
        """

        self.root = Path(root)
        self.classes = list(classes)
        self.transform = transform
        self.strict_shape = strict_shape

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        samples: List[_Sample] = []
        for cls in self.classes:
            if cls not in _LABELS:
                raise ValueError(f"Unknown class '{cls}'. Known: {sorted(_LABELS)}")

            cls_dir = self.root / cls
            if not cls_dir.exists():
                # Allow partial datasets, but warn-by-silence; caller can check len().
                continue

            for p in sorted(cls_dir.rglob("*.npy")):
                if p.is_file():
                    samples.append(_Sample(path=p, label=_LABELS[cls]))

        if len(samples) == 0:
            raise RuntimeError(
                f"No .npy files found under {self.root} for classes {self.classes}"
            )

        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self._samples[idx]
        arr = np.load(s.path)

        if arr.shape != (64, 33, 3):
            arr = preprocess_skeleton(arr)

        if self.transform is not None:
            arr = self.transform(arr)

        if self.strict_shape and arr.shape != (64, 33, 3):
            raise ValueError(f"Bad sample shape from {s.path}: {arr.shape}")

        x = torch.from_numpy(arr).float()  # (64, 33, 3)
        y = int(s.label)
        return x, y

    @property
    def samples(self) -> List[Tuple[str, int]]:
        """Convenience: list of (path, label)."""
        return [(str(s.path), s.label) for s in self._samples]
