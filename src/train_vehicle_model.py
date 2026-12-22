"""
Custom YOLO11n Fine-Tuning Script (CPU-Friendly for 8 GB RAM Laptops).

Fine-tunes pretrained yolo11n.pt on the curated 4-class traffic dataset
(datasets/vehicles/data.yaml) and copies the best checkpoint to:
    models/vehicle_detector/best.pt

Also archives training metrics & plots inside output/evaluation/training_run/.
"""

import shutil
from pathlib import Path
from ultralytics import YOLO

from config import (
    BASELINE_VEHICLE_MODEL,
    CUSTOM_VEHICLE_MODEL,
    EVAL_DIR,
    VEHICLE_DATASET_DIR,
    ensure_directories,
)


def train_custom_model(
    epochs: int = 22,
    imgsz: int = 480,
    batch: int = 8,
    device: str = "cpu",
) -> Path:
    ensure_directories()
    data_yaml = VEHICLE_DATASET_DIR / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset config not found at {data_yaml}. Run 'python -m src.prepare_dataset' first."
        )

    run_dir = EVAL_DIR / "training_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    print("=====================================================")
    print("  FINE-TUNING CUSTOM YOLO11n VEHICLE DETECTOR")
    print("=====================================================")
    print(f"Base weights : {BASELINE_VEHICLE_MODEL}")
    print(f"Dataset YAML : {data_yaml}")
    print(f"Epochs       : {epochs}")
    print(f"Image size   : {imgsz}")
    print(f"Batch size   : {batch}")
    print(f"Device       : {device}")
    print("-----------------------------------------------------")

    model = YOLO(str(BASELINE_VEHICLE_MODEL))
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=2,
        patience=22,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.05,
        mosaic=0.4,
        mixup=0.0,
        fliplr=0.5,
        hsv_v=0.35,
        project=str(EVAL_DIR),
        name="training_run",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Expected trained weights not found at {best_pt}")

    CUSTOM_VEHICLE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, CUSTOM_VEHICLE_MODEL)
    print(f"\n[Training] Custom model saved to: {CUSTOM_VEHICLE_MODEL}")
    return CUSTOM_VEHICLE_MODEL


if __name__ == "__main__":
    train_custom_model()
