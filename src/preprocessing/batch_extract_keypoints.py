"""Batch extract BlazePose keypoints for all videos under data/raw.

- Scans class folders (e.g., benchpress/, deadlift/, squat/)
- Mirrors folder structure into data_processed/
- Saves one .npy per video using the same base name (spaces -> underscores)
- Skips videos that already have an output .npy

Usage:
  python -m src.preprocessing.batch_extract_keypoints

Optional args:
  --input-root data\raw
  --output-root data_processed
  --max-per-class 5
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from src.preprocessing.extract_blazepose_keypoints import extract_keypoints


_VIDEO_EXTS = {".mp4", ".mov"}  # compared in lowercase


def _iter_video_files(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in _VIDEO_EXTS:
            yield p


def _to_output_path(input_root: Path, output_root: Path, video_path: Path) -> Path:
    rel = video_path.relative_to(input_root)
    # Keep folder structure, but sanitize filename (spaces -> underscores) and change extension.
    stem = rel.stem.replace(" ", "_")
    out_rel = rel.with_name(stem + ".npy")
    return output_root / out_rel


def process_all_videos(
    *,
    input_root: str | os.PathLike = "data/raw",
    output_root: str | os.PathLike = "data_processed",
    class_folders: Optional[Sequence[str]] = ("benchpress", "deadlift", "squat"),
    max_per_class: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """Process all videos under input_root and save .npy under output_root.

    Args:
        input_root: Root directory containing class folders.
        output_root: Root directory to write .npy outputs.
        class_folders: If provided, only process these first-level folders.
                      If None, all first-level folders under input_root are processed.
        max_per_class: If set, process at most N videos per class folder (useful for smoke tests).

    Returns:
        A list of (video_path, output_path) for newly processed files.
    """

    in_root = Path(input_root)
    out_root = Path(output_root)

    if not in_root.exists():
        raise FileNotFoundError(f"Input root not found: {in_root}")

    if class_folders is None:
        classes = [p.name for p in in_root.iterdir() if p.is_dir()]
    else:
        classes = list(class_folders)

    processed: List[Tuple[str, str]] = []

    for cls in classes:
        cls_in = in_root / cls
        if not cls_in.exists():
            print(f"[WARN] Class folder not found, skipping: {cls_in}")
            continue

        cls_videos = sorted(_iter_video_files(cls_in))
        if max_per_class is not None:
            cls_videos = cls_videos[: max_per_class]

        total = len(cls_videos)
        print(f"\n==> {cls}: {total} video(s)")

        for i, vid in enumerate(cls_videos, start=1):
            out_path = _to_output_path(in_root, out_root, vid)
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if out_path.exists():
                print(f"[{cls}] {i}/{total} SKIP (exists): {vid.name} -> {out_path}")
                continue

            print(f"[{cls}] {i}/{total} RUN : {vid.name} -> {out_path}")
            extract_keypoints(str(vid), str(out_path))
            processed.append((str(vid), str(out_path)))

    print(f"\nDone. Newly processed: {len(processed)} file(s).")
    return processed


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch extract BlazePose keypoints for all videos")
    p.add_argument("--input-root", default="data\\raw", help="Input root folder")
    p.add_argument("--output-root", default="data_processed", help="Output root folder")
    p.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional limit per class folder (smoke test)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    process_all_videos(
        input_root=args.input_root,
        output_root=args.output_root,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
