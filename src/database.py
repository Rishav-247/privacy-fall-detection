"""SQLite alert persistence storing strictly anonymized fall metadata.

Raw camera frames are never persisted. Only timestamps, kinematic summaries,
model confidence, and optional anonymized 2D keypoint snapshots are recorded.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("fall_alerts.db")


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the anonymized alerts table if it does not exist."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                confidence REAL NOT NULL,
                max_torso_angle_deg REAL NOT NULL,
                min_aspect_ratio REAL NOT NULL,
                post_event_motion REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                skeleton_snapshot_json TEXT
            )
            """
        )
        conn.commit()


def log_alert(
    confidence: float,
    max_torso_angle_deg: float,
    min_aspect_ratio: float,
    post_event_motion: float,
    skeleton_snapshot: list[list[float]] | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a new fall alert and return its row ID."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    snapshot_json = json.dumps(skeleton_snapshot) if skeleton_snapshot is not None else None

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO alerts (
                created_at, confidence, max_torso_angle_deg,
                min_aspect_ratio, post_event_motion, status, skeleton_snapshot_json
            ) VALUES (?, ?, ?, ?, ?, 'OPEN', ?)
            """,
            (
                created_at,
                confidence,
                max_torso_angle_deg,
                min_aspect_ratio,
                post_event_motion,
                snapshot_json,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def list_alerts(limit: int = 25, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return most recent fall alerts."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, confidence, max_torso_angle_deg,
                   min_aspect_ratio, post_event_motion, status
            FROM alerts
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def acknowledge_alert(alert_id: int, db_path: Path = DEFAULT_DB_PATH) -> bool:
    """Mark an alert as ACKNOWLEDGED by caregiver."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "UPDATE alerts SET status = 'ACKNOWLEDGED' WHERE id = ?",
            (alert_id,),
        )
        conn.commit()
        return cursor.rowcount > 0
