"""FastAPI service for privacy-preserving fall detection and caregiver alerts."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.database import DEFAULT_DB_PATH, acknowledge_alert, init_db, list_alerts, log_alert
from src.pose_features import FEATURE_NAMES, compute_window_features

MODEL_PATH = Path("models/fall_detector.joblib")
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
ALERT_COOLDOWN_SEC = 10.0

app = FastAPI(
    title="Privacy-Preserving Elderly Fall Detection API",
    description="Processes anonymized skeletal pose windows only; raw video is never stored.",
    version="1.0.0",
)

_last_alert_ts: float = 0.0
_cached_artifact: dict[str, Any] | None = None


class PoseWindowRequest(BaseModel):
    frames: list[list[list[float]]] = Field(
        ...,
        description="Sequence of frames, each containing 33 [x, y, ...] pose landmarks.",
    )
    fps: float = Field(default=30.0, gt=0.0, le=120.0)


def _load_model_artifact() -> dict[str, Any] | None:
    global _cached_artifact
    if _cached_artifact is None and MODEL_PATH.exists():
        _cached_artifact = joblib.load(MODEL_PATH)
    return _cached_artifact


def _heuristic_fall_score(features: dict[str, float]) -> float:
    """Transparent fallback scoring when no trained .joblib artifact is loaded yet."""
    score = 0.0
    if features["max_torso_angle_deg"] >= 55.0:
        score += 0.40
    if features["min_aspect_ratio"] <= 0.95:
        score += 0.25
    if features["peak_hip_drop_speed"] >= 0.35:
        score += 0.20
    if features["post_event_motion"] <= 0.02:
        score += 0.15
    return round(min(score, 0.99), 4)


@app.on_event("startup")
def startup_event() -> None:
    init_db(DEFAULT_DB_PATH)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    artifact = _load_model_artifact()
    return {
        "status": "ok",
        "privacy_mode": "skeleton_only_no_raw_video_saved",
        "model_loaded": artifact is not None,
        "model_name": artifact["model_name"] if artifact else "kinematic_heuristic_fallback",
    }


@app.post("/api/analyze-window")
def analyze_window(payload: PoseWindowRequest) -> dict[str, Any]:
    global _last_alert_ts
    try:
        features = compute_window_features(payload.frames, fps=payload.fps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    artifact = _load_model_artifact()
    if artifact is not None:
        vec = np.array([[features[name] for name in FEATURE_NAMES]], dtype=np.float64)
        confidence = float(artifact["model"].predict_proba(vec)[0, 1])
        threshold = float(artifact["threshold"])
        model_used = str(artifact["model_name"])
    else:
        confidence = _heuristic_fall_score(features)
        threshold = 0.65
        model_used = "kinematic_heuristic_fallback"

    is_fall = confidence >= threshold
    alert_id: int | None = None
    now = time.monotonic()

    if is_fall and (now - _last_alert_ts >= ALERT_COOLDOWN_SEC):
        # Store only the final anonymized 2D coordinates (never images).
        final_xy = [[round(pt[0], 4), round(pt[1], 4)] for pt in payload.frames[-1]]
        alert_id = log_alert(
            confidence=confidence,
            max_torso_angle_deg=features["max_torso_angle_deg"],
            min_aspect_ratio=features["min_aspect_ratio"],
            post_event_motion=features["post_event_motion"],
            skeleton_snapshot=final_xy,
            db_path=DEFAULT_DB_PATH,
        )
        _last_alert_ts = now

    return {
        "fall_detected": is_fall,
        "confidence": round(confidence, 4),
        "threshold": threshold,
        "model_used": model_used,
        "alert_id": alert_id,
        "raw_frames_stored": 0,
        "features": {k: round(v, 4) for k, v in features.items()},
    }


@app.get("/api/alerts")
def get_alerts(limit: int = 25) -> dict[str, Any]:
    return {"alerts": list_alerts(limit=limit, db_path=DEFAULT_DB_PATH)}


@app.post("/api/alerts/{alert_id}/acknowledge")
def ack_alert(alert_id: int) -> dict[str, Any]:
    updated = acknowledge_alert(alert_id, db_path=DEFAULT_DB_PATH)
    if not updated:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"id": alert_id, "status": "ACKNOWLEDGED"}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
