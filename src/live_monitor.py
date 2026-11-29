"""Real-time laptop webcam / RTSP / video monitor with skeleton-only display.

Reads frames strictly in RAM using OpenCV + MediaPipe Pose, scores 30-frame
sliding windows with the trained model (or kinematic fallback), logs alerts to
SQLite, and renders an anonymized stick-figure preview window.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np

from src.app import _heuristic_fall_score
from src.database import DEFAULT_DB_PATH, init_db, log_alert
from src.pose_features import FEATURE_NAMES, compute_window_features

POSE_EDGES = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (0, 11), (0, 12),
)


def _draw_skeleton_canvas(
    width: int,
    height: int,
    landmarks: np.ndarray | None,
    fall_detected: bool,
    confidence: float,
    status_text: str,
) -> np.ndarray:
    import cv2

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (24, 18, 11)  # BGR dark navy background

    if landmarks is not None:
        color = (68, 68, 239) if fall_detected else (248, 189, 56)
        for a, b in POSE_EDGES:
            pa = (int(landmarks[a, 0] * width), int(landmarks[a, 1] * height))
            pb = (int(landmarks[b, 0] * width), int(landmarks[b, 1] * height))
            cv2.line(canvas, pa, pb, color, 3)

        for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            pt = (int(landmarks[idx, 0] * width), int(landmarks[idx, 1] * height))
            cv2.circle(canvas, pt, 5, color, -1)

    banner_color = (68, 68, 239) if fall_detected else (94, 197, 34)
    cv2.putText(
        canvas,
        f"SafePose Privacy View | {status_text} ({confidence * 100:.1f}%)",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        banner_color,
        2,
    )
    cv2.putText(
        canvas,
        "Raw video stays in RAM only (press Q to quit)",
        (16, height - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (195, 164, 147),
        1,
    )
    return canvas


def run_live_monitor(
    source: str,
    model_path: Path,
    window_size: int = 30,
    stride: int = 10,
    cooldown_sec: float = 10.0,
) -> None:
    import cv2
    import mediapipe as mp

    init_db(DEFAULT_DB_PATH)
    artifact = joblib.load(model_path) if model_path.exists() else None
    capture_src: int | str = int(source) if source.isdigit() else source

    cap = cv2.VideoCapture(capture_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0

    buffer: deque[np.ndarray] = deque(maxlen=window_size)
    frame_count = 0
    last_alert_ts = 0.0
    fall_detected = False
    confidence = 0.0
    status_text = "WAITING FOR FULL BODY"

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

                current_landmarks: np.ndarray | None = None
                if result.pose_landmarks:
                    current_landmarks = np.array(
                        [[lm.x, lm.y, lm.z, lm.visibility] for lm in result.pose_landmarks.landmark],
                        dtype=np.float64,
                    )
                    buffer.append(current_landmarks)
                    frame_count += 1

                    if len(buffer) == window_size and frame_count % stride == 0:
                        feats = compute_window_features(list(buffer), fps=fps)
                        if artifact is not None:
                            vec = np.array([[feats[name] for name in FEATURE_NAMES]], dtype=np.float64)
                            confidence = float(artifact["model"].predict_proba(vec)[0, 1])
                            threshold = float(artifact["threshold"])
                        else:
                            confidence = _heuristic_fall_score(feats)
                            threshold = 0.65

                        fall_detected = confidence >= threshold
                        status_text = "FALL ALERT" if fall_detected else "NORMAL"

                        now = time.monotonic()
                        if fall_detected and (now - last_alert_ts >= cooldown_sec):
                            final_xy = [
                                [round(float(pt[0]), 4), round(float(pt[1]), 4)]
                                for pt in current_landmarks
                            ]
                            alert_id = log_alert(
                                confidence=confidence,
                                max_torso_angle_deg=feats["max_torso_angle_deg"],
                                min_aspect_ratio=feats["min_aspect_ratio"],
                                post_event_motion=feats["post_event_motion"],
                                skeleton_snapshot=final_xy,
                                db_path=DEFAULT_DB_PATH,
                            )
                            last_alert_ts = now
                            print(f"[ALERT #{alert_id}] Fall detected (confidence={confidence:.2f})")
                else:
                    status_text = "NO PERSON DETECTED"

                h, w = frame.shape[:2]
                preview = _draw_skeleton_canvas(
                    width=w,
                    height=h,
                    landmarks=current_landmarks,
                    fall_detected=fall_detected,
                    confidence=confidence,
                    status_text=status_text,
                )
                cv2.imshow("SafePose - Privacy-Preserving Fall Monitor", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live fall detection on webcam or video.")
    parser.add_argument("--source", default="0", help="Camera index (0) or video/RTSP path.")
    parser.add_argument("--model-path", type=Path, default=Path("models/fall_detector.joblib"))
    args = parser.parse_args()
    run_live_monitor(source=args.source, model_path=args.model_path)


if __name__ == "__main__":
    main()
