"""
Multi-Object Vehicle Tracking Module (YOLO11n + ByteTrack).
"""

from pathlib import Path
import cv2
from config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_TRACKER,
)
from src.vehicle_detector import load_vehicle_detector


def track_vehicles(video_path: str | Path, model_path: str | Path | None = None) -> None:
    """Standalone tracking preview for Module 2 testing."""
    model, is_custom, classes = load_vehicle_detector(model_path)
    tag = "Custom Fine-Tuned" if is_custom else "Baseline Pretrained"
    print(f"[Tracker] Loaded {tag} model with ByteTrack.")

    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=DEFAULT_TRACKER,
        imgsz=DEFAULT_IMGSZ,
        device=DEFAULT_DEVICE,
        classes=classes,
        conf=DEFAULT_CONF_THRESHOLD,
        iou=DEFAULT_IOU_THRESHOLD,
        verbose=False,
    )
    for result in results:
        frame = result.plot()
        cv2.imshow(f"Vehicle Tracking ({tag})", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
