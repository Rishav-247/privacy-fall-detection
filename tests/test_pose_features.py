"""Unit tests for privacy-preserving pose kinematic feature calculations."""

from __future__ import annotations

import numpy as np

from src.pose_features import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    compute_window_features,
    extract_frame_kinematics,
)


def _make_pose(hip_x: float, hip_y: float, torso_dx: float, torso_dy: float) -> np.ndarray:
    """Create a synthetic 33-landmark pose array for testing."""
    pts = np.tile(np.array([hip_x, hip_y, 0.0, 1.0]), (33, 1))
    pts[LEFT_SHOULDER, :2] = [hip_x + torso_dx - 0.03, hip_y - torso_dy]
    pts[RIGHT_SHOULDER, :2] = [hip_x + torso_dx + 0.03, hip_y - torso_dy]
    pts[LEFT_HIP, :2] = [hip_x - 0.03, hip_y]
    pts[RIGHT_HIP, :2] = [hip_x + 0.03, hip_y]
    pts[LEFT_ANKLE, :2] = [hip_x - 0.04, hip_y + 0.28]
    pts[RIGHT_ANKLE, :2] = [hip_x + 0.04, hip_y + 0.28]
    return pts


def test_upright_pose_has_near_zero_angle_and_tall_aspect_ratio() -> None:
    pose = _make_pose(hip_x=0.5, hip_y=0.5, torso_dx=0.0, torso_dy=0.22)
    feats = extract_frame_kinematics(pose)
    assert feats["torso_angle_deg"] < 5.0
    assert feats["bbox_aspect_ratio"] > 2.0


def test_horizontal_pose_has_large_torso_angle() -> None:
    pose = _make_pose(hip_x=0.4, hip_y=0.75, torso_dx=0.25, torso_dy=0.02)
    feats = extract_frame_kinematics(pose)
    assert feats["torso_angle_deg"] > 75.0


def test_fall_window_captures_drop_speed_and_low_post_motion() -> None:
    frames = []
    for idx in range(30):
        if idx < 15:
            p = idx / 14.0
            frames.append(_make_pose(0.45, 0.45 + p * 0.30, p * 0.22, 0.22 * (1.0 - 0.85 * p)))
        else:
            frames.append(_make_pose(0.45, 0.75, 0.22, 0.03))

    summary = compute_window_features(frames, fps=30.0)
    assert summary["max_torso_angle_deg"] > 70.0
    assert summary["peak_hip_drop_speed"] > 0.3
    assert summary["post_event_motion"] < 0.01
