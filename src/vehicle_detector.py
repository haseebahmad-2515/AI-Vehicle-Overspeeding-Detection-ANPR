"""
Vehicle Detection Module (Custom Fine-Tuned YOLO11n or Baseline Fallback).
"""

from pathlib import Path
import cv2
from ultralytics import YOLO

from config import (
    COCO_VEHICLE_CLASSES,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    get_active_vehicle_model,
)


def load_vehicle_detector(model_path: str | Path | None = None) -> tuple[YOLO, bool, list[int] | None]:
    """
    Load either the specified/custom fine-tuned YOLO model or baseline yolo11n.pt.
    Returns (model, is_custom_model, classes_filter).
    """
    if model_path is None:
        path, is_custom = get_active_vehicle_model()
    else:
        path = Path(model_path)
        is_custom = path.name != "yolo11n.pt"
    model = YOLO(str(path))
    classes = None if is_custom else COCO_VEHICLE_CLASSES
    return model, is_custom, classes


def detect_vehicles(video_path: str | Path, model_path: str | Path | None = None) -> None:
    """Standalone detection preview for Module 1 testing."""
    model, is_custom, classes = load_vehicle_detector(model_path)
    tag = "Custom Fine-Tuned" if is_custom else "Baseline Pretrained"
    print(f"[Detector] Loaded {tag} model.")

    results = model.predict(
        source=str(video_path),
        stream=True,
        imgsz=DEFAULT_IMGSZ,
        device=DEFAULT_DEVICE,
        classes=classes,
        conf=DEFAULT_CONF_THRESHOLD,
        verbose=False,
    )
    for result in results:
        frame = result.plot()
        cv2.imshow(f"Vehicle Detection ({tag})", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
