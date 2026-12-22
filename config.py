"""
Centralized configuration for the AI-Based Vehicle Overspeeding Detection
and Automated Number Plate Recognition (ANPR) System.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATASETS_DIR = BASE_DIR / "datasets"
VIDEOS_DIR = DATASETS_DIR / "videos"
CALIBRATION_DIR = DATASETS_DIR / "calibration"
VEHICLE_DATASET_DIR = DATASETS_DIR / "vehicles"

MODELS_DIR = BASE_DIR / "models"
BASELINE_VEHICLE_MODEL = BASE_DIR / "yolo11n.pt"
CUSTOM_VEHICLE_MODEL = MODELS_DIR / "vehicle_detector" / "best.pt"
PLATE_MODEL_PATH = MODELS_DIR / "plate_detector" / "best.pt"

OUTPUT_DIR = BASE_DIR / "output"
PROCESSED_VIDEOS_DIR = OUTPUT_DIR / "processed_videos"
EVIDENCE_DIR = OUTPUT_DIR / "evidence"
VEHICLE_CROPS_DIR = EVIDENCE_DIR / "vehicles"
PLATE_CROPS_DIR = EVIDENCE_DIR / "plates"
LOGS_DIR = OUTPUT_DIR / "logs"
EVAL_DIR = OUTPUT_DIR / "evaluation"

DATABASE_PATH = OUTPUT_DIR / "traffic_violations.db"
CSV_LOG_PATH = LOGS_DIR / "violations.csv"
DEFAULT_OUTPUT_VIDEO = OUTPUT_DIR / "processed_video.mp4"
MODEL_COMPARISON_JSON = EVAL_DIR / "model_comparison.json"

# ---------------------------------------------------------------------------
# Default Video & Detection Settings
# ---------------------------------------------------------------------------
# Auto-match default video & calibration across the project
DEFAULT_VIDEO = VIDEOS_DIR / "131232-749706873 (1).mp4"
DEFAULT_CALIBRATION = CALIBRATION_DIR / f"{DEFAULT_VIDEO.stem}_calibration.json"

# Custom fine-tuned 4-class vehicle dataset mapping
CUSTOM_VEHICLE_CLASSES = {
    0: "car",
    1: "motorcycle",
    2: "bus",
    3: "truck",
}

# Standard COCO IDs for baseline pretrained yolo11n.pt
COCO_VEHICLE_CLASSES = [2, 3, 5, 7]
COCO_TO_CUSTOM_MAP = {
    2: 0,  # car
    3: 1,  # motorcycle
    5: 2,  # bus
    7: 3,  # truck
}

DEFAULT_CONF_THRESHOLD = 0.40
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_IMGSZ = 640
DEFAULT_DEVICE = "cpu"
DEFAULT_TRACKER = "bytetrack.yaml"

# ---------------------------------------------------------------------------
# Speed Estimation & Violation Rules
# ---------------------------------------------------------------------------
DEFAULT_SPEED_LIMIT_KMH = 90.0
REQUIRED_OVERSPEED_FRAMES = 5
SPEED_WINDOW_FRAMES = 12       # Sliding window for smoothed displacement/time
SPEED_EMA_ALPHA = 0.35         # Exponential moving average smoothing factor
MIN_TRACK_DISPLACEMENT_M = 0.05
MAX_PLAUSIBLE_SPEED_KMH = 220.0

# ---------------------------------------------------------------------------
# ANPR Settings
# ---------------------------------------------------------------------------
MIN_VEHICLE_CROP_WIDTH = 95
MIN_VEHICLE_CROP_HEIGHT = 75
PLATE_CONF_THRESHOLD = 0.25
MIN_PLATE_CHARS = 4
MAX_PLATE_CHARS = 10
ANPR_FRAME_INTERVAL = 2        # Run OCR every Nth frame for eligible vehicles

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def ensure_directories() -> None:
    """Ensure all required output and model directories exist."""
    for directory in (
        OUTPUT_DIR,
        PROCESSED_VIDEOS_DIR,
        EVIDENCE_DIR,
        VEHICLE_CROPS_DIR,
        PLATE_CROPS_DIR,
        LOGS_DIR,
        EVAL_DIR,
        CALIBRATION_DIR,
        MODELS_DIR / "vehicle_detector",
        MODELS_DIR / "plate_detector",
    ):
        directory.mkdir(parents=True, exist_ok=True)


def get_active_vehicle_model() -> tuple[Path, bool]:
    """Return (model_path, is_custom_model)."""
    if CUSTOM_VEHICLE_MODEL.exists() and CUSTOM_VEHICLE_MODEL.stat().st_size > 100_000:
        return CUSTOM_VEHICLE_MODEL, True
    return BASELINE_VEHICLE_MODEL, False


def get_calibration_path_for_video(video_path: str | Path) -> Path | None:
    """
    Return the matching calibration JSON for a video ONLY if one exists for it.
    Never silently fall back to another camera angle's calibration (prevents
    misaligned homography overlays and wrong speeds on new/portrait videos).
    """
    stem = Path(video_path).stem
    candidate = CALIBRATION_DIR / f"{stem}_calibration.json"
    if candidate.exists():
        return candidate
    return None


def get_output_video_path(video_path: str | Path) -> Path:
    """Return the dedicated processed video path for a specific input video."""
    stem = Path(video_path).stem
    return PROCESSED_VIDEOS_DIR / f"{stem}_processed.mp4"


def get_default_speed_limit_for_video(video_path: str | Path) -> float:
    """Read speed_limit_kmh from matching calibration JSON if available."""
    import json
    cal_path = get_calibration_path_for_video(video_path)
    if cal_path is not None and cal_path.exists():
        try:
            data = json.loads(cal_path.read_text(encoding="utf-8"))
            if "speed_limit_kmh" in data:
                return float(data["speed_limit_kmh"])
        except Exception:
            pass
    return DEFAULT_SPEED_LIMIT_KMH
