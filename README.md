# SafePose — Privacy-Preserving Elderly Fall Detection

An end-to-end Machine Learning & Caregiver Alert system that detects elderly falls **without saving or transmitting raw camera video**. Frames are converted in-memory into anonymized 33-point skeletal pose landmarks, evaluated across sliding temporal windows, and logged to SQLite only as anonymized kinematic metadata.

## Why Privacy-by-Design?
Continuous 24/7 home camera recording creates severe privacy risks. SafePose ensures:
- **Zero raw video storage:** Camera frames exist only transiently in RAM during landmark extraction.
- **Skeleton-only inference:** Classifiers operate purely on geometric kinematics (torso tilt angle, bounding-box aspect ratio, hip drop velocity, and post-event stillness).
- **Minimal alert telemetry:** Only timestamps, confidence scores, and anonymized 2D coordinates are persisted in SQLite.

## Architecture
```text
Webcam / Video (RAM only)
   └─▶ MediaPipe Pose (33 keypoints)
         └─▶ Sliding-Window Kinematics (src/pose_features.py)
               └─▶ Subject-Aware ML Classifier (src/train.py)
                     └─▶ FastAPI + SQLite Alert Log (src/app.py, src/database.py)
                           └─▶ Caregiver Skeleton Dashboard (frontend/)
```

## Project Structure
- `src/pose_features.py` — Pure-NumPy kinematic feature extraction from 33 pose landmarks.
- `src/pose_extractor.py` — In-memory OpenCV + MediaPipe converter from raw video folders (`data/raw/{adl,fall}`) to anonymized CSV windows.
- `src/train.py` — Subject-grouped (`GroupShuffleSplit`) training comparing Logistic Regression and Random Forest, with recall-focused F2 threshold tuning.
- `src/database.py` — SQLite persistence for anonymized fall alerts and caregiver acknowledgements.
- `src/app.py` — FastAPI REST API + static Caregiver Dashboard.
- `frontend/` — Interactive skeleton-only caregiver monitor (includes standalone static demo mode for GitHub Pages).
- `tests/` — Unit tests for kinematic geometry and sliding-window features.

## Quickstart

### 1. Setup Virtual Environment
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest
```

### 3. Train on Public Datasets (or Smoke Test)
For real benchmarking, place fall and normal daily activity (ADL) videos from public datasets such as **UR Fall Detection (URFD)**, **UP-Fall**, or **Le2i** under:
```text
data/raw/
  ├── adl/
  └── fall/
```
Then extract anonymized pose windows and train:
```bash
python -m src.pose_extractor --raw-dir data/raw --output-csv data/processed/pose_windows.csv
python -m src.train --data-csv data/processed/pose_windows.csv --model-out models/fall_detector.joblib
```
To smoke-test the training pipeline immediately without downloading videos first:
```bash
python -m src.train --demo-synthetic --model-out models/fall_detector.joblib
```

### 4. Start the API & Caregiver Dashboard
```bash
uvicorn src.app:app --reload
```
Open `http://127.0.0.1:8000/` in your browser.
