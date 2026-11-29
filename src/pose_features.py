"""Kinematic feature extraction from anonymized MediaPipe Pose landmarks.

All computations operate purely on 2D/3D skeletal coordinates—never on raw RGB pixels.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# MediaPipe Pose 33-landmark indices used for fall kinematics
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

FEATURE_NAMES: tuple[str, ...] = (
    "max_torso_angle_deg",
    "mean_torso_angle_deg",
    "end_torso_angle_deg",
    "min_aspect_ratio",
    "end_aspect_ratio",
    "peak_hip_drop_speed",
    "hip_height_change",
    "post_event_motion",
)


def _midpoint(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Return the 2D midpoint between two landmark coordinate vectors."""
    return (p1[:2] + p2[:2]) * 0.5


def extract_frame_kinematics(landmarks: np.ndarray | Sequence[Sequence[float]]) -> dict[str, float]:
    """Compute privacy-preserving geometric features for a single pose frame.

    Args:
        landmarks: Array-like of shape (33, >=2) with normalized (x, y, ...) coordinates
            where x in [0, 1] left-to-right and y in [0, 1] top-to-bottom.

    Returns:
        Dictionary with hip_y, shoulder_y, torso_angle_deg, and bbox_aspect_ratio.
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 29 or pts.shape[1] < 2:
        raise ValueError(f"Expected landmarks of shape (33, >=2), got {pts.shape}")

    shoulder_mid = _midpoint(pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER])
    hip_mid = _midpoint(pts[LEFT_HIP], pts[RIGHT_HIP])

    # Vector from hip to shoulder; in image coordinates, up is negative y.
    dx = float(shoulder_mid[0] - hip_mid[0])
    dy_up = float(hip_mid[1] - shoulder_mid[1])

    # Angle from vertical: 0 deg = upright, 90 deg = horizontal, >90 deg = inverted.
    torso_angle_deg = math.degrees(math.atan2(abs(dx), max(dy_up, 1e-6)))
    if dy_up < 0:
        torso_angle_deg = 180.0 - math.degrees(math.atan2(abs(dx), abs(dy_up)))

    xy = pts[:, :2]
    width = float(np.max(xy[:, 0]) - np.min(xy[:, 0]))
    height = float(np.max(xy[:, 1]) - np.min(xy[:, 1]))
    bbox_aspect_ratio = height / max(width, 1e-4)

    return {
        "hip_y": float(hip_mid[1]),
        "shoulder_y": float(shoulder_mid[1]),
        "torso_angle_deg": float(torso_angle_deg),
        "bbox_aspect_ratio": float(bbox_aspect_ratio),
    }


def compute_window_features(
    frame_sequence: Sequence[np.ndarray | Sequence[Sequence[float]]],
    fps: float = 30.0,
) -> dict[str, float]:
    """Aggregate a temporal window of pose frames into classifier features.

    Args:
        frame_sequence: Sequence of landmark arrays (minimum 3 frames).
        fps: Frame rate of the input stream for velocity scaling.

    Returns:
        Dictionary matching FEATURE_NAMES.
    """
    if len(frame_sequence) < 3:
        raise ValueError("At least 3 frames are required to compute temporal features.")
    if fps <= 0:
        raise ValueError("fps must be positive.")

    kinematics = [extract_frame_kinematics(frame) for frame in frame_sequence]
    hip_y = np.array([k["hip_y"] for k in kinematics], dtype=np.float64)
    torso_angles = np.array([k["torso_angle_deg"] for k in kinematics], dtype=np.float64)
    aspect_ratios = np.array([k["bbox_aspect_ratio"] for k in kinematics], dtype=np.float64)

    # Positive diff means hip is moving downward in image coordinates.
    hip_velocities = np.diff(hip_y) * fps
    peak_hip_drop_speed = float(np.max(hip_velocities))

    # Measure motion in the final third of the window to distinguish falls from quick squats/sits.
    tail_start = max(1, (2 * len(hip_y)) // 3)
    post_event_motion = float(np.std(hip_y[tail_start:]))

    return {
        "max_torso_angle_deg": float(np.max(torso_angles)),
        "mean_torso_angle_deg": float(np.mean(torso_angles)),
        "end_torso_angle_deg": float(torso_angles[-1]),
        "min_aspect_ratio": float(np.min(aspect_ratios)),
        "end_aspect_ratio": float(aspect_ratios[-1]),
        "peak_hip_drop_speed": peak_hip_drop_speed,
        "hip_height_change": float(hip_y[-1] - hip_y[0]),
        "post_event_motion": post_event_motion,
    }
