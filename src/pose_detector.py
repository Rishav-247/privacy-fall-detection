"""Unified MediaPipe Pose detector supporting both Tasks API and legacy Solutions API.

MediaPipe >= 0.10.21+ / 1.x removed `mp.solutions` in favor of
`mediapipe.tasks.python.vision.PoseLandmarker`. This module provides a single
`PoseDetector` context manager that works across versions.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
DEFAULT_TASK_PATH = Path("models/pose_landmarker_lite.task")


def ensure_pose_task_model(model_path: Path = DEFAULT_TASK_PATH) -> Path:
    """Download the lightweight MediaPipe PoseLandmarker .task bundle if absent."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe pose landmarker model to {model_path}...")
    urllib.request.urlretrieve(POSE_TASK_URL, model_path)
    return model_path


class PoseDetector:
    """Context-managed wrapper returning (33, 4) normalized pose landmarks."""

    def __init__(
        self,
        task_model_path: Path = DEFAULT_TASK_PATH,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.task_model_path = task_model_path
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._detector = None
        self._use_tasks = False
        self._last_ts_ms = -1

    def __enter__(self) -> "PoseDetector":
        import mediapipe as mp

        if hasattr(mp, "tasks"):
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                PoseLandmarker,
                PoseLandmarkerOptions,
                RunningMode,
            )

            model_file = ensure_pose_task_model(self.task_model_path)
            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_file)),
                running_mode=RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self.min_detection_confidence,
                min_pose_presence_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._detector = PoseLandmarker.create_from_options(options)
            self._use_tasks = True
        elif hasattr(mp, "solutions"):
            self._detector = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._use_tasks = False
        else:
            raise RuntimeError("Unsupported mediapipe installation: neither tasks nor solutions found.")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._detector is not None and hasattr(self._detector, "close"):
            self._detector.close()
        self._detector = None

    def detect_landmarks(self, rgb_frame: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """Return (33, 4) [x, y, z, visibility] array for the primary person or None."""
        if self._detector is None:
            raise RuntimeError("PoseDetector must be used inside a 'with' block.")

        if self._use_tasks:
            import mediapipe as mp

            ts_ms = max(int(timestamp_ms), self._last_ts_ms + 1)
            self._last_ts_ms = ts_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._detector.detect_for_video(mp_image, ts_ms)
            if not result.pose_landmarks:
                return None
            landmarks = result.pose_landmarks[0]
        else:
            result = self._detector.process(rgb_frame)
            if not result.pose_landmarks:
                return None
            landmarks = result.pose_landmarks.landmark

        return np.array(
            [
                [
                    lm.x,
                    lm.y,
                    lm.z,
                    float(lm.visibility) if lm.visibility is not None else 1.0,
                ]
                for lm in landmarks
            ],
            dtype=np.float64,
        )
