"""Skeleton preprocessing utilities.

Contract:
- Input: sequence np.ndarray with shape (T, 33, 3)
- Output: np.ndarray with shape (64, 33, 3)

Steps:
1) Temporal resampling to 64 frames (linear interpolation, NaN-safe)
2) Spatial normalization: center body and scale to a stable reference

Missing keypoints:
- Expected to be NaNs (as produced by the extractor). This module keeps NaNs during
  interpolation if a joint is missing for all frames.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


_TARGET_LEN = 64


def _nan_interp_1d(x: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """NaN-safe 1D interpolation.

    If fewer than 2 finite points exist, returns all-NaN (or the constant value if 1 point).
    """

    t_old = np.arange(x.shape[0], dtype=np.float32)
    mask = np.isfinite(x)

    if mask.sum() == 0:
        return np.full_like(t_new, np.nan, dtype=np.float32)
    if mask.sum() == 1:
        val = float(x[mask][0])
        return np.full_like(t_new, val, dtype=np.float32)

    return np.interp(t_new, t_old[mask], x[mask]).astype(np.float32)


def _resample_sequence(seq: np.ndarray, target_len: int = _TARGET_LEN) -> np.ndarray:
    if seq.ndim != 3 or seq.shape[1:] != (33, 3):
        raise ValueError(f"Expected shape (T, 33, 3), got {seq.shape}")

    t = seq.shape[0]
    if t == 0:
        return np.full((target_len, 33, 3), np.nan, dtype=np.float32)

    if t == target_len:
        return seq.astype(np.float32)

    # Map new indices to old time [0, t-1]
    t_new = np.linspace(0, t - 1, target_len, dtype=np.float32)

    out = np.empty((target_len, 33, 3), dtype=np.float32)
    for j in range(33):
        for c in range(3):
            out[:, j, c] = _nan_interp_1d(seq[:, j, c].astype(np.float32), t_new)
    return out


def _robust_center_scale(seq: np.ndarray) -> np.ndarray:
    """Center and scale a (T, 33, 3) sequence.

    Center:
      - translate so the per-frame midpoint of hips is at the origin if available.
      - fallback: per-frame nanmean over joints.

    Scale:
      - per-frame distance between shoulders OR hips (whichever is available), using nanmedian.
      - fallback: global nanstd.

    Output keeps NaNs where inputs are NaN.
    """

    seq = seq.astype(np.float32, copy=True)

    # MediaPipe Pose landmark indices (BlazePose):
    # 11 left_shoulder, 12 right_shoulder, 23 left_hip, 24 right_hip
    L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24

    hips = (seq[:, L_HIP, :] + seq[:, R_HIP, :]) / 2.0
    shoulders = (seq[:, L_SH, :] + seq[:, R_SH, :]) / 2.0

    # Prefer hips midpoint if finite; otherwise fallback to nanmean over joints.
    center = hips
    bad_center = ~np.isfinite(center).all(axis=1)
    if bad_center.any():
        center_fallback = np.nanmean(seq, axis=1)
        center[bad_center] = center_fallback[bad_center]

    seq = seq - center[:, None, :]

    # Scale reference: shoulder width then hip width.
    sh_width = np.linalg.norm(seq[:, L_SH, :] - seq[:, R_SH, :], axis=1)
    hip_width = np.linalg.norm(seq[:, L_HIP, :] - seq[:, R_HIP, :], axis=1)

    scale_candidates = np.where(np.isfinite(sh_width), sh_width, np.nan)
    scale = np.nanmedian(scale_candidates)

    if not np.isfinite(scale) or scale < 1e-6:
        scale = np.nanmedian(hip_width)

    if not np.isfinite(scale) or scale < 1e-6:
        # Last resort: use global std over finite values.
        scale = float(np.nanstd(seq))

    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0

    seq = seq / np.float32(scale)
    return seq


def preprocess_skeleton(sequence: np.ndarray) -> np.ndarray:
    """Preprocess skeleton data.

    Steps:
    1) Resample to 64 frames
    2) Center + scale normalize

    Args:
        sequence: np.ndarray of shape (T, 33, 3)

    Returns:
        np.ndarray of shape (64, 33, 3), float32
    """

    seq64 = _resample_sequence(sequence, _TARGET_LEN)
    seq64 = _robust_center_scale(seq64)
    return seq64.astype(np.float32)
