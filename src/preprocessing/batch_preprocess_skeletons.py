"""Batch preprocess skeleton .npy files.

- Input root:  data_processed/
- Output root: data_final/

For each .npy under input root:
  - load array (T, 33, 3)
  - apply preprocess_skeleton() -> (64, 33, 3)
  - save under output root with same relative path

Skips outputs that already exist.

Usage:
  python -m src.preprocessing.batch_preprocess_skeletons

Optional args:
  --input-root data_processed
  --output-root data_final
  --limit 10
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.preprocessing.skeleton_preprocess import preprocess_skeleton


def process_all_npy(
    *,
    input_root: str | Path = "data_processed",
    output_root: str | Path = "data_final",
    limit: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """Preprocess all .npy skeleton files under input_root into output_root.

    Returns list of (input_path, output_path) for newly processed files.
    """

    in_root = Path(input_root)
    out_root = Path(output_root)

    if not in_root.exists():
        raise FileNotFoundError(f"Input root not found: {in_root}")

    files = sorted([p for p in in_root.rglob("*.npy") if p.is_file()])
    if limit is not None:
        files = files[:limit]

    total = len(files)
    processed: List[Tuple[str, str]] = []

    print(f"Found {total} .npy file(s) under {in_root}")

    for i, in_path in enumerate(files, start=1):
        rel = in_path.relative_to(in_root)
        out_path = out_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists():
            print(f"[{i}/{total}] SKIP (exists): {rel}")
            continue

        print(f"[{i}/{total}] RUN : {rel}")
        seq = np.load(in_path)
        out = preprocess_skeleton(seq)

        if out.shape != (64, 33, 3):
            raise ValueError(f"Unexpected output shape for {in_path}: {out.shape}")

        np.save(out_path, out.astype(np.float32))
        processed.append((str(in_path), str(out_path)))

    print(f"Done. Newly processed: {len(processed)} file(s).")
    return processed


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch preprocess skeleton .npy files")
    p.add_argument("--input-root", default="data_processed")
    p.add_argument("--output-root", default="data_final")
    p.add_argument("--limit", type=int, default=None, help="Optional limit for smoke tests")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    process_all_npy(input_root=args.input_root, output_root=args.output_root, limit=args.limit)


if __name__ == "__main__":
    main()
