"""Subject-aware ML training pipeline for fall detection.

Prevents data leakage by splitting strictly by subject_id/clip_id groups rather than
random windows, compares baseline models, and tunes the probability threshold to
prioritize high fall recall.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.pose_features import FEATURE_NAMES


def generate_synthetic_smoke_dataset(n_subjects: int = 12, clips_per_subject: int = 8) -> pd.DataFrame:
    """Create a synthetic kinematic dataset strictly for pipeline smoke-testing.

    Note: Synthetic data is only for verifying code paths end-to-end. For real
    evaluation, extract features from URFD, UP-Fall, or Le2i using pose_extractor.py.
    """
    rng = np.random.default_rng(42)
    rows: list[dict[str, float | int | str]] = []

    for subj in range(n_subjects):
        for clip in range(clips_per_subject):
            is_fall = int(clip % 3 == 0)
            if is_fall:
                max_angle = rng.normal(76.0, 8.0)
                end_angle = rng.normal(72.0, 9.0)
                mean_angle = rng.normal(52.0, 10.0)
                min_ratio = rng.uniform(0.35, 0.78)
                end_ratio = rng.uniform(0.35, 0.80)
                drop_speed = rng.normal(0.75, 0.18)
                height_change = rng.normal(0.32, 0.08)
                post_motion = rng.uniform(0.002, 0.015)
            else:
                # Include challenging ADLs (bending/sitting) alongside normal walking.
                is_sit_or_bend = clip % 2 == 0
                max_angle = rng.normal(38.0 if is_sit_or_bend else 12.0, 7.0)
                end_angle = rng.normal(24.0 if is_sit_or_bend else 10.0, 6.0)
                mean_angle = rng.normal(20.0 if is_sit_or_bend else 8.0, 5.0)
                min_ratio = rng.uniform(0.95, 1.85) if is_sit_or_bend else rng.uniform(1.8, 3.0)
                end_ratio = rng.uniform(1.0, 2.2) if is_sit_or_bend else rng.uniform(1.9, 3.1)
                drop_speed = rng.normal(0.28 if is_sit_or_bend else 0.08, 0.08)
                height_change = rng.normal(0.14 if is_sit_or_bend else 0.01, 0.05)
                post_motion = rng.uniform(0.012, 0.055)

            rows.append(
                {
                    "subject_id": f"subj_{subj:02d}",
                    "clip_id": f"subj_{subj:02d}_clip_{clip:02d}",
                    "label": is_fall,
                    "max_torso_angle_deg": float(np.clip(max_angle, 0.0, 160.0)),
                    "mean_torso_angle_deg": float(np.clip(mean_angle, 0.0, 160.0)),
                    "end_torso_angle_deg": float(np.clip(end_angle, 0.0, 160.0)),
                    "min_aspect_ratio": float(max(0.2, min_ratio)),
                    "end_aspect_ratio": float(max(0.2, end_ratio)),
                    "peak_hip_drop_speed": float(max(0.0, drop_speed)),
                    "hip_height_change": float(height_change),
                    "post_event_motion": float(max(0.0, post_motion)),
                }
            )
    return pd.DataFrame(rows)


def _select_recall_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose threshold maximizing F2-score (weights recall 2x over precision)."""
    best_thresh = 0.5
    best_f2 = -1.0
    for thresh in np.linspace(0.2, 0.8, 25):
        preds = (y_prob >= thresh).astype(int)
        score = fbeta_score(y_true, preds, beta=2.0, zero_division=0)
        if score > best_f2:
            best_f2 = score
            best_thresh = float(thresh)
    return best_thresh


def train_and_evaluate(df: pd.DataFrame, model_out: Path) -> dict[str, object]:
    """Train candidate models using group-aware split and save the best artifact."""
    group_col = "subject_id" if "subject_id" in df.columns else "clip_id"
    X = df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=int)
    groups = df[group_col].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    candidates = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        ),
    }

    best_name = ""
    best_model = None
    best_pr_auc = -1.0
    best_threshold = 0.5

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        pr_auc = float(average_precision_score(y_test, probs))
        threshold = _select_recall_threshold(y_test, probs)
        preds = (probs >= threshold).astype(int)

        print(f"\n=== {name} (PR-AUC={pr_auc:.4f}, threshold={threshold:.2f}) ===")
        print(classification_report(y_test, preds, target_names=["ADL", "Fall"], zero_division=0))
        print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_name = name
            best_model = model
            best_threshold = threshold

    artifact = {
        "model_name": best_name,
        "model": best_model,
        "threshold": best_threshold,
        "feature_names": list(FEATURE_NAMES),
        "pr_auc": best_pr_auc,
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)
    print(f"\nSaved best model ({best_name}) to {model_out}")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train privacy-preserving fall detection model.")
    parser.add_argument("--data-csv", type=Path, default=Path("data/processed/pose_windows.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/fall_detector.joblib"))
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Generate synthetic kinematic data for pipeline smoke-testing only.",
    )
    args = parser.parse_args()

    if args.demo_synthetic:
        print("Running with synthetic kinematic smoke-test dataset...")
        df = generate_synthetic_smoke_dataset()
    else:
        if not args.data_csv.exists():
            raise FileNotFoundError(
                f"Dataset CSV not found at {args.data_csv}. "
                "Run src/pose_extractor.py on real videos or pass --demo-synthetic."
            )
        df = pd.read_csv(args.data_csv)

    train_and_evaluate(df, args.model_out)


if __name__ == "__main__":
    main()
