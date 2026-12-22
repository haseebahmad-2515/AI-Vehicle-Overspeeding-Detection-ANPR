"""
Quantitative Model Evaluation & Baseline Comparison Script.

Compares:
  1. Baseline pretrained yolo11n.pt (COCO classes 2, 3, 5, 7 remapped to 0..3)
  2. Custom fine-tuned models/vehicle_detector/best.pt

Evaluates on the *held-out temporal test split* (datasets/vehicles/images/test)
and measures:
  - Precision, Recall, F1, mAP@50
  - Average CPU Inference Latency (ms/frame) & FPS
  - Roadside VMS Sign False-Positive Count on traffic1.mp4 (key domain metric!)

Saves results to:
  - output/evaluation/model_comparison.json
  - output/evaluation/model_comparison.png
"""

import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from config import (
    BASELINE_VEHICLE_MODEL,
    COCO_TO_CUSTOM_MAP,
    COCO_VEHICLE_CLASSES,
    CUSTOM_VEHICLE_MODEL,
    EVAL_DIR,
    VEHICLE_DATASET_DIR,
    ensure_directories,
)
from src.prepare_dataset import TRAFFIC1_FP_ZONES, box_iou


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        boxes.append({"cls": cls_id, "box": (x1, y1, x2, y2)})
    return boxes


def evaluate_detector(
    model_path: Path,
    is_custom: bool,
    test_images: list[Path],
    test_labels_dir: Path,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.50,
) -> dict:
    model = YOLO(str(model_path))
    classes = None if is_custom else COCO_VEHICLE_CLASSES

    tp = fp = fn = 0
    sign_fps = 0
    duplicate_boxes = 0
    all_preds_with_tp: list[tuple[float, int]] = []
    total_gt = 0
    latencies_ms: list[float] = []
    per_cls = {cid: {"tp": 0, "fp": 0, "fn": 0, "gt": 0} for cid in range(4)}

    for img_path in test_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = load_gt_boxes(test_labels_dir / f"{img_path.stem}.txt", w, h)
        total_gt += len(gt_boxes)
        for g in gt_boxes:
            if g["cls"] in per_cls:
                per_cls[g["cls"]]["gt"] += 1

        t0 = time.perf_counter()
        res = model.predict(
            img,
            imgsz=480,
            conf=conf_thresh,
            iou=0.50,
            classes=classes,
            device="cpu",
            verbose=False,
        )[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds: list[dict] = []
        if res.boxes is not None:
            for b in res.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                conf = float(b.conf[0])
                raw_cls = int(b.cls[0])
                cls_id = raw_cls if is_custom else COCO_TO_CUSTOM_MAP.get(raw_cls, -1)
                if cls_id < 0:
                    continue
                preds.append({"cls": cls_id, "conf": conf, "box": (x1, y1, x2, y2)})

        # Check roadside sign false positives (scaled from 1920x1080 -> w x h)
        if img_path.stem.startswith("traffic1_"):
            sx, sy = w / 1920.0, h / 1080.0
            for p in preds:
                for fx1, fy1, fx2, fy2 in TRAFFIC1_FP_ZONES:
                    scaled_zone = (fx1 * sx, fy1 * sy, fx2 * sx, fy2 * sy)
                    if box_iou(p["box"], scaled_zone) > 0.25:
                        sign_fps += 1

        # Check overlapping duplicate class boxes on the same object
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                if preds[i]["cls"] != preds[j]["cls"] and box_iou(preds[i]["box"], preds[j]["box"]) > 0.55:
                    duplicate_boxes += 1

        # Standard greedy matching for Precision / Recall / AP@50
        preds.sort(key=lambda d: d["conf"], reverse=True)
        matched_gt: set[int] = set()
        for p in preds:
            best_iou = 0.0
            best_idx = -1
            for gi, g in enumerate(gt_boxes):
                if gi in matched_gt or g["cls"] != p["cls"]:
                    continue
                iou = box_iou(p["box"], g["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_idx)
                tp += 1
                per_cls[p["cls"]]["tp"] += 1
                all_preds_with_tp.append((p["conf"], 1))
            else:
                fp += 1
                per_cls[p["cls"]]["fp"] += 1
                all_preds_with_tp.append((p["conf"], 0))
        for gi, g in enumerate(gt_boxes):
            if gi not in matched_gt and g["cls"] in per_cls:
                per_cls[g["cls"]]["fn"] += 1
        fn += len(gt_boxes) - len(matched_gt)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-6, precision + recall)

    # Compute AP@50 from sorted predictions
    all_preds_with_tp.sort(key=lambda x: x[0], reverse=True)
    if all_preds_with_tp and total_gt > 0:
        tps = np.array([x[1] for x in all_preds_with_tp], dtype=np.float32)
        fps_arr = 1.0 - tps
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(fps_arr)
        recs = cum_tp / float(total_gt)
        precs = cum_tp / np.maximum(1e-6, cum_tp + cum_fp)
        # 101-point interpolation
        mrec = np.concatenate(([0.0], recs, [1.0]))
        mpre = np.concatenate(([1.0], precs, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        ap50 = float(np.trapezoid(mpre, mrec))
    else:
        ap50 = 0.0

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    cls_names = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
    per_class_metrics = {}
    for cid, cname in cls_names.items():
        st = per_cls[cid]
        if st["gt"] == 0 and st["fp"] == 0:
            continue
        cp = st["tp"] / max(1, st["tp"] + st["fp"])
        cr = st["tp"] / max(1, st["tp"] + st["fn"])
        per_class_metrics[cname] = {
            "gt": st["gt"],
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "precision": round(cp, 4),
            "recall": round(cr, 4),
        }

    return {
        "model": str(model_path.name),
        "type": "Custom Fine-Tuned YOLO11n" if is_custom else "Baseline Pretrained YOLO11n",
        "test_images": len(test_images),
        "ground_truth_boxes": total_gt,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "map50": round(ap50, 4),
        "per_class": per_class_metrics,
        "sign_false_positives": sign_fps,
        "duplicate_class_boxes": duplicate_boxes,
        "avg_latency_ms": round(avg_ms, 1),
        "inference_fps": round(fps, 1),
    }


def save_comparison_chart(baseline: dict, custom: dict, out_path: Path) -> None:
    metrics = ["Precision", "Recall", "F1 Score", "mAP@50"]
    base_vals = [baseline["precision"], baseline["recall"], baseline["f1_score"], baseline["map50"]]
    cust_vals = [custom["precision"], custom["recall"], custom["f1_score"], custom["map50"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#0e1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#e6edf3")
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    x = np.arange(len(metrics))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, base_vals, w, label="Baseline yolo11n.pt", color="#58a6ff")
    b2 = axes[0].bar(x + w / 2, cust_vals, w, label="Custom Fine-Tuned", color="#2ea043")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, color="#e6edf3")
    axes[0].set_title("Detection Accuracy (Held-Out Test Split)", color="#ffffff", fontsize=12, fontweight="bold")
    axes[0].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.02,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                color="#e6edf3",
                fontsize=9,
            )

    err_labels = ["VMS Sign\nFalse Positives", "Duplicate\nClass Boxes"]
    err_base = [baseline["sign_false_positives"], baseline["duplicate_class_boxes"]]
    err_cust = [custom["sign_false_positives"], custom["duplicate_class_boxes"]]
    x2 = np.arange(len(err_labels))
    e1 = axes[1].bar(x2 - w / 2, err_base, w, label="Baseline yolo11n.pt", color="#f85149")
    e2 = axes[1].bar(x2 + w / 2, err_cust, w, label="Custom Fine-Tuned", color="#2ea043")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(err_labels, color="#e6edf3")
    axes[1].set_title("Domain-Specific Errors (Lower is Better)", color="#ffffff", fontsize=12, fontweight="bold")
    axes[1].set_ylim(0, max(3, max(err_base + err_cust) * 1.35))
    axes[1].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
    for bars in (e1, e2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.15,
                f"{int(h)}",
                ha="center",
                va="bottom",
                color="#e6edf3",
                fontsize=10,
            )

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, facecolor="#0e1117")
    plt.close(fig)


def run_comparison() -> dict:
    ensure_directories()
    test_img_dir = VEHICLE_DATASET_DIR / "images" / "test"
    test_lbl_dir = VEHICLE_DATASET_DIR / "labels" / "test"
    test_images = sorted(test_img_dir.glob("*.jpg"))
    if not test_images:
        raise RuntimeError(f"No test images found in {test_img_dir}")

    print("[Eval] Evaluating baseline pretrained yolo11n.pt...")
    baseline = evaluate_detector(BASELINE_VEHICLE_MODEL, False, test_images, test_lbl_dir)
    print(json.dumps(baseline, indent=2))

    if not CUSTOM_VEHICLE_MODEL.exists():
        raise FileNotFoundError(f"Custom model not found at {CUSTOM_VEHICLE_MODEL}")

    print("[Eval] Evaluating custom fine-tuned best.pt...")
    custom = evaluate_detector(CUSTOM_VEHICLE_MODEL, True, test_images, test_lbl_dir)
    print(json.dumps(custom, indent=2))

    report = {
        "baseline": baseline,
        "custom": custom,
        "notes": (
            "Evaluated on held-out temporal test blocks from traffic1.mp4 and traffic.mp4. "
            "Labels were produced via teacher-assisted semi-automated annotation (yolo11s.pt) "
            "with class-agnostic NMS and verified VMS traffic-sign hard-negative suppression."
        ),
    }

    out_json = EVAL_DIR / "model_comparison.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    out_png = EVAL_DIR / "model_comparison.png"
    save_comparison_chart(baseline, custom, out_png)
    print(f"[Eval] Saved comparison report: {out_json} and {out_png}")
    return report


if __name__ == "__main__":
    run_comparison()
