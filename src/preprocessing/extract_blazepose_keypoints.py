"""Extract MediaPipe BlazePose 33 keypoints from a video and save as .npy.

Output tensor shape: (T, 33, 3) where T is number of frames.
Coordinates: x, y, z (normalized to [0, 1]).

Usage (CLI):
  python -m src.preprocessing.extract_blazepose_keypoints --video <path> --out <path>

Or import:
  from src.preprocessing.extract_blazepose_keypoints import extract_keypoints
"""

from __future__ import annotations

import argparse
import os
from typing import Optional, Tuple

import cv2
import numpy as np


def _safe_keypoints_frame(
    pose_landmarks,
    image_size: Tuple[int, int],
    *,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Convert MediaPipe landmarks to a (33, 3) float32 array.

    - Returns NaNs if landmarks are missing.
    - Clamps x/y/z to [0, 1] (MediaPipe x/y are already normalized; z is relative).

    Note: `image_size` currently unused for normalization because we keep normalized coords.
    It's kept in the signature in case you want pixel-space later.
    """

    kps = np.full((33, 3), fill_value, dtype=np.float32)

    if pose_landmarks is None or getattr(pose_landmarks, "landmark", None) is None:
        return kps

    lms = pose_landmarks.landmark
    if len(lms) < 33:
        # Defensive: MediaPipe BlazePose should provide 33 but handle unexpected cases.
        n = min(len(lms), 33)
    else:
        n = 33

    for i in range(n):
        lm = lms[i]
        # MediaPipe pose: x and y are image normalized. z is in the same scale as x.
        x = float(getattr(lm, "x", fill_value))
        y = float(getattr(lm, "y", fill_value))
        z = float(getattr(lm, "z", fill_value))

        if np.isfinite(x):
            x = float(np.clip(x, 0.0, 1.0))
        if np.isfinite(y):
            y = float(np.clip(y, 0.0, 1.0))
        # z can be negative; requirement says normalize to 0..1.
        # We clamp to [0,1] to satisfy the contract (safe + bounded).
        if np.isfinite(z):
            z = float(np.clip(z, 0.0, 1.0))

        kps[i, 0] = x
        kps[i, 1] = y
        kps[i, 2] = z

    return kps


def extract_keypoints(
    video_path: str,
    output_path: str,
    *,
    model_complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    fill_value: float = np.nan,
    max_frames: Optional[int] = None,
) -> np.ndarray:
    """Extract BlazePose keypoints for each frame and save to .npy.

    Args:
        video_path: Path to input video.
        output_path: Path to output .npy file.
        model_complexity: MediaPipe model complexity (0/1/2).
        min_detection_confidence: Pose detection threshold.
        min_tracking_confidence: Pose tracking threshold.
        fill_value: Value to use for missing keypoints (default: NaN).
        max_frames: If set, stops after this many frames.

    Returns:
        keypoints: np.ndarray with shape (T, 33, 3), dtype float32.
    """

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Import mediapipe lazily so the module can be imported without it.
    import mediapipe as mp

    mp_pose = mp.solutions.pose

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames_kps = []
    frame_idx = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            h, w = frame_bgr.shape[:2]

            # MediaPipe expects RGB.
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = pose.process(frame_rgb)

            kps = _safe_keypoints_frame(
                res.pose_landmarks, (h, w), fill_value=fill_value
            )
            frames_kps.append(kps)

            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break

    cap.release()

    keypoints = np.stack(frames_kps, axis=0).astype(np.float32) if frames_kps else np.zeros((0, 33, 3), dtype=np.float32)

    # If fill_value is not finite, keep it as-is; otherwise clamp to [0,1] globally.
    if np.isfinite(fill_value):
        keypoints = np.clip(keypoints, 0.0, 1.0)

    np.save(output_path, keypoints)
    return keypoints


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract 33 BlazePose keypoints to .npy")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument("--out", required=True, help="Path to output .npy")
    p.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2])
    p.add_argument("--min-det", type=float, default=0.5)
    p.add_argument("--min-track", type=float, default=0.5)
    p.add_argument("--fill", type=float, default=float("nan"), help="Fill value for missing keypoints")
    p.add_argument("--max-frames", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    extract_keypoints(
        args.video,
        args.out,
        model_complexity=args.model_complexity,
        min_detection_confidence=args.min_det,
        min_tracking_confidence=args.min_track,
        fill_value=args.fill,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
