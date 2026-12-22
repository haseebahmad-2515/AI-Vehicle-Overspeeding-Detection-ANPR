# AI-Based Vehicle Overspeeding Detection and Automated Number Plate Recognition (ANPR) System

An end-to-end computer vision system that detects and tracks vehicles across motorway CCTV footage, estimates their real-world speeds using **calibrated perspective homography**, flags overspeeding violations with persistence filtering, extracts registration plates using **two-stage ANPR + EasyOCR**, archives timestamped evidence in **SQLite & CSV**, and presents everything inside an interactive **Streamlit dashboard**.

> **Academic Scope Note:** This project is an academic computer vision prototype designed for research, evaluation, and demonstration—not a legally certified enforcement/e-challan instrument. Per the project scope decision, **overspeeding detection + multi-object tracking + ANPR** form the core system (helmet detection and traffic-signal red-light detection were intentionally excluded to keep the system focused, accurate, and thoroughly evaluated).

---

## System Architecture

```text
Traffic Video (MP4 / CCTV)
        │
        ▼
[1] Custom Fine-Tuned YOLO11n Vehicle Detector  (models/vehicle_detector/best.pt)
    Classes: car (0), motorcycle (1), bus (2), truck (3)
        │
        ▼
[2] ByteTrack Multi-Object Tracker  (bytetrack.yaml)
    Maintains persistent Track IDs across consecutive frames
        │
        ▼
[3] Perspective Homography Speed Estimator  (src/speed_estimator.py)
    4-point calibration → Bird's-Eye View (meters) → Sliding-window + EMA smoothing
        │
        ▼
[4] Overspeeding Violation Rule Engine  (src/violation_detector.py)
    ROI check + N-frame persistence + deduplication per Track ID
        │
        ▼
[5] Two-Stage ANPR + OCR  (src/plate_recognition.py)
    Vehicle crop → Fine-tuned YOLO11n plate detector → CLAHE/Sharpen/Otsu → EasyOCR voting
        │
        ▼
[6] Evidence Manager + SQLite + Clean CSV  (src/database.py, src/evidence_manager.py)
    Full annotated frame + vehicle crop + plate crop + metadata
        │
        ▼
[7] Interactive Streamlit Dashboard  (dashboard/app.py)
    H.264 video viewer, searchable violations, evidence gallery, Plotly analytics, model comparison
```

---

## Project Structure

```text
AI_overspeeding/
├── config.py                        # Centralized paths, thresholds, and model settings
├── main.py                          # End-to-end CLI pipeline runner
├── requirements.txt                 # Verified Python dependencies
├── README.md                        # Project documentation
├── datasets/
│   ├── videos/                      # Input CCTV traffic footage (traffic1.mp4, traffic.mp4)
│   ├── calibration/                 # Homography JSONs + Bird's-Eye View verification images
│   └── vehicles/                    # Curated 4-class YOLO dataset (data.yaml + train/val/test)
├── models/
│   ├── vehicle_detector/best.pt     # Custom fine-tuned YOLO11n vehicle detector
│   └── plate_detector/best.pt       # Fine-tuned YOLO11n license plate detector
├── src/
│   ├── calibrate_camera.py          # Homography calibration & BEV visualizer
│   ├── prepare_dataset.py           # Semi-automated dataset builder + negative cleaning
│   ├── train_vehicle_model.py       # CPU-friendly YOLO11n fine-tuning script
│   ├── vehicle_detector.py          # Module 1: Vehicle detector loader & preview
│   ├── vehicle_tracker.py           # Module 2: ByteTrack tracker preview
│   ├── speed_estimator.py           # Module 3: Homography + sliding-window EMA speed engine
│   ├── violation_detector.py        # Module 4: Persistence-filtered overspeeding engine
│   ├── plate_recognition.py         # Module 5: Vehicle-crop ANPR + EasyOCR reader
│   ├── database.py                  # Module 6: SQLite schema, CRUD, and clean CSV export
│   ├── evidence_manager.py          # Full-frame, vehicle-crop, and plate-crop saver
│   └── video_processor.py           # HUD pills, metadata, H.264 browser transcoding
├── dashboard/
│   └── app.py                       # Streamlit analytics & surveillance dashboard
├── notebooks/
│   └── train_yolo_colab.py          # Optional Google Colab T4 GPU scale-up script
├── tests/
│   ├── verify_pipeline.py           # Automated math, logic, and DB verification tests
│   └── evaluate_models.py           # Baseline vs Custom YOLO11n benchmark & chart
└── output/
    ├── processed_video.mp4          # Latest mirrored browser-playable H.264 video
    ├── processed_videos/            # Per-video outputs (<stem>_processed.mp4)
    ├── traffic_violations.db        # SQLite database (violations + run_summary tables)
    ├── logs/violations.csv          # Synchronized CSV violation export
    ├── evidence/                    # Annotated frames + vehicles/ + plates/ crops
    └── evaluation/                  # Training curves, confusion matrix, comparison report
```

---

## Quick Start (Windows PowerShell)

### 1. Activate Virtual Environment
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 2. Verify Core Modules
```powershell
python -m tests.verify_pipeline
```

### 3. Rebuild Calibration / Dataset / Train Model (Already Completed)
```powershell
python -m src.calibrate_camera
python -m src.prepare_dataset
python -m src.train_vehicle_model
python -m tests.evaluate_models
```

### 4. Run the Full Detection, Speed, & ANPR Pipeline
```powershell
# Uses DEFAULT_VIDEO from config.py and auto-loads its calibration & speed limit
python main.py --max-frames 300

# Override video and speed limit directly from CLI
python main.py --video datasets/videos/traffic1.mp4 --speed-limit 90 --max-frames 900
```

### 5. Launch the Streamlit Dashboard
```powershell
streamlit run dashboard/app.py
```

---

## Key Technical Improvements Over Baseline Prototype

1. **Custom Fine-Tuned YOLO11n (3-Video Balanced Dataset):** Trained across **all 3 videos** (`132` images / `780` cleaned boxes across `car=644`, `motorcycle=67`, `truck=67`, `bus=0`, temporal block split) with class-agnostic NMS, verified VMS sign negative suppression, flat-SUV `truck → car` cleaning, and jeepney `bus → truck` consistency. On the 21-image held-out test split (`149` GT boxes), custom `best.pt` achieves **mAP@50 = `0.8357`** (vs `0.7140`), **F1 = `0.8087`** (vs `0.6846`), **motorcycle recall = `0.6250`** (vs `0.1667`, 3.75× better), **VMS sign FPs = `0`** (vs `14`), **duplicate boxes = `1`** (vs `7`), and **CPU speed = `19.1 FPS`** (vs `11.9 FPS`).
2. **Perspective Homography Calibration + Guardrails:** Exact 4-point road-plane homography calibrated for **every** video (`traffic1.mp4`, `traffic.mp4`, and portrait `131232-749706873 (1).mp4`), with aspect-ratio mismatch protection, resolution auto-scaling, and an **Interactive Camera Calibration Studio** in Tab 4 of the Streamlit dashboard.
3. **Smoothed Multi-Frame Speed Estimation:** Replaced noisy single-frame pixel speed (which produced spikes like `234.69 km/h`) with a sliding-window displacement/time estimator + Exponential Moving Average smoothing + ROI zone filtering + physical plausibility clamping.
4. **Two-Stage Vehicle-Crop ANPR:** Runs plate detection inside cropped vehicle bounding boxes instead of full 1080p frames (dramatically increasing recall), with CLAHE/bilateral/sharpening/Otsu preprocessing and length-weighted multi-frame OCR voting (so short fragments do not overwrite full plates).
5. **Auto-Synced Per-Video Outputs & Crash-Safe Runs:** Saves each video to `output/processed_videos/<stem>_processed.mp4` (and mirrors to `output/processed_video.mp4`), auto-matches calibration & speed limit, backs up/restores DB/CSV/evidence if a run is interrupted, enforces even dimensions for portrait/odd-size H.264 browser playback, and adapts the HUD cleanly for both landscape and portrait videos.
