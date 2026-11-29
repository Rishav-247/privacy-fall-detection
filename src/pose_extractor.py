"""In-memory pose landmark extractor for building anonymized training datasets.

Reads video clips frame-by-frame in RAM using OpenCV + MediaPipe Pose, extracts
33 skeletal landmarks, and exports sliding-window kinematic features to CSV.
No raw video frames or images are ever saved to disk.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.pose_features import FEATURE_NAMES, compute_window_features


def extract_pose_windows_from_video(
    video_path: Path,
    label: int,
    subject_id: str,
    window_size: int = 30,
    stride: int = 10,
) -> list[dict[str, float | int | str]]:
    """Extract sliding-window kinematic feature rows from a single video clip."""
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0

    pose_frames: list[np.ndarray] = []
    mp_pose = mp.solutions.pose

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                if result.pose_landmarks:
                    landmarks = np.array(
                        [[lm.x, lm.y, lm.z, lm.visibility] for lm in result.pose_landmarks.landmark],
                        dtype=np.float64,
                    )
                    pose_frames.append(landmarks)
    finally:
        cap.release()

    rows: list[dict[str, float | int | str]] = []
    if len(pose_frames) < window_size:
        return rows

    clip_id = video_path.stem
    for start in range(0, len(pose_frames) - window_size + 1, stride):
        window = pose_frames[start : start + window_size]
        feats = compute_window_features(window, fps=fps)
        rows.append(
            {
                "subject_id": subject_id,
                "clip_id": clip_id,
                "window_start": start,
                "label": label,
                **{name: feats[name] for name in FEATURE_NAMES},
            }
        )
    return rows


def build_dataset_csv(
    raw_dir: Path,
    output_csv: Path,
    window_size: int = 30,
    stride: int = 10,
) -> pd.DataFrame:
    """Convert raw_dir/{adl,fall} videos into an anonymized feature CSV."""
    class_dirs = {"adl": 0, "fall": 1}
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    all_rows: list[dict[str, float | int | str]] = []

    for folder_name, label in class_dirs.items():
        class_path = raw_dir / folder_name
        if not class_path.exists():
            continue
        for video_path in sorted(class_path.rglob("*")):
            if video_path.suffix.lower() not in video_exts:
                continue
            # Use parent folder or filename prefix as subject/clip group to avoid leakage.
            subject_id = (
                video_path.parent.name
                if video_path.parent != class_path
                else video_path.stem.split("_")[0]
            )
            all_rows.extend(
                extract_pose_windows_from_video(
                    video_path=video_path,
                    label=label,
                    subject_id=subject_id,
                    window_size=window_size,
                    stride=stride,
                )
            )

    df = pd.DataFrame(all_rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract anonymized pose features from videos.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/processed/pose_windows.csv"))
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()

    df = build_dataset_csv(args.raw_dir, args.output_csv, args.window_size, args.stride)
    print(f"Saved {len(df)} anonymized pose windows to {args.output_csv}")


if __name__ == "__main__":
    main()
