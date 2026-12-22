"""
Curated 4-Class Vehicle Dataset Builder (Semi-Automated Teacher Annotation + Hard-Negative Cleaning).

Samples diverse frames from traffic1.mp4 and traffic.mp4 across separated
temporal blocks (preventing train/val/test leakage), annotates them using a
stronger teacher model (yolo11s.pt) with:
  1. Class-agnostic NMS (eliminates duplicate car+truck boxes on the same vehicle)
  2. Verified hard-negative suppression (removes the stationary VMS traffic sign
     in traffic1.mp4 that baseline yolo11n misclassifies as a bus/truck)
  3. Proper 4-class remapping: 0=car, 1=motorcycle, 2=bus, 3=truck

Saves a YOLO-format dataset in datasets/vehicles/ with data.yaml and a visual
verification grid (datasets/vehicles/sample_labels.jpg).
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from config import (
    COCO_TO_CUSTOM_MAP,
    COCO_VEHICLE_CLASSES,
    CUSTOM_VEHICLE_CLASSES,
    VEHICLE_DATASET_DIR,
    VIDEOS_DIR,
)

# Verified stationary non-vehicle false-positive region in traffic1.mp4
# (roadside VMS matrix sign '9448A' frequently misclassified as bus/truck by baseline yolo11n)
TRAFFIC1_FP_ZONES = [
    (115, 190, 275, 385),  # (x1, y1, x2, y2) in 1920x1080
]

# Non-road sky/treeline crop guards
TRAFFIC_MAX_TOP_Y = 380       # traffic.mp4 (3840x2160)
CITY_PORTRAIT_MAX_TOP_Y = 930  # 131232-749706873 (1).mp4 (1080x1920)


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def is_in_fp_zone(box: tuple[float, float, float, float], video_name: str) -> bool:
    if video_name != "traffic1.mp4":
        return False
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    for fx1, fy1, fx2, fy2 in TRAFFIC1_FP_ZONES:
        if fx1 <= cx <= fx2 and fy1 <= cy <= fy2:
            # Also require high overlap with the stationary sign box
            if box_iou(box, (fx1, fy1, fx2, fy2)) > 0.25:
                return True
    return False


def class_agnostic_nms(
    detections: list[dict], iou_thresh: float = 0.50
) -> list[dict]:
    """Keep only the highest-confidence box when two classes overlap on one vehicle."""
    detections = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept: list[dict] = []
    for det in detections:
        if all(box_iou(det["box"], k["box"]) < iou_thresh for k in kept):
            kept.append(det)
    return kept


def split_temporal_indices(total_frames: int, n_samples: int, seed: int = 42) -> dict[str, list[int]]:
    """
    Split frame indices by *temporal block* (not random frame shuffle)
    so val/test frames come from unseen time segments.
    """
    # Divide video into 10 contiguous temporal segments:
    # segments 0,1,2,4,5,7,8 -> train (70%), seg 3 -> val, seg 6 -> test, seg 9 -> split
    seg_len = total_frames // 10
    train_segs = [0, 1, 2, 4, 5, 7, 8]
    val_segs = [3, 9]
    test_segs = [6]

    def sample_from_segs(segs: list[int], count: int) -> list[int]:
        pool: list[int] = []
        for s in segs:
            start = s * seg_len + 5
            end = min(total_frames - 5, (s + 1) * seg_len - 5)
            if end > start:
                pool.extend(range(start, end, max(1, (end - start) // max(1, count * 2))))
        rng = random.Random(seed + len(segs))
        if len(pool) <= count:
            return sorted(pool)
        # evenly spaced sample from pool
        idxs = np.linspace(0, len(pool) - 1, count, dtype=int)
        return sorted({pool[i] for i in idxs})

    n_train = int(round(n_samples * 0.70))
    n_val = int(round(n_samples * 0.15))
    n_test = max(1, n_samples - n_train - n_val)
    return {
        "train": sample_from_segs(train_segs, n_train),
        "val": sample_from_segs(val_segs, n_val),
        "test": sample_from_segs(test_segs, n_test),
    }


def annotate_and_save(
    teacher: YOLO,
    video_path: Path,
    splits: dict[str, list[int]],
    out_root: Path,
    max_side: int = 960,
    conf_thresh: float = 0.40,
) -> tuple[dict[str, int], list[np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    stats = {"images": 0, "boxes": 0, "fp_removed": 0, "dups_removed": 0, "aspect_relabels_applied": 0}
    class_counts = {name: 0 for name in CUSTOM_VEHICLE_CLASSES.values()}
    preview_tiles: list[np.ndarray] = []

    for split_name, frame_indices in splits.items():
        img_dir = out_root / "images" / split_name
        lbl_dir = out_root / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for fn in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ok, frame = cap.read()
            if not ok:
                continue

            h, w = frame.shape[:2]
            res = teacher.predict(
                frame,
                imgsz=640,
                conf=conf_thresh,
                iou=0.55,
                classes=COCO_VEHICLE_CLASSES,
                device="cpu",
                verbose=False,
            )[0]

            raw_dets: list[dict] = []
            if res.boxes is not None:
                for b in res.boxes:
                    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                    conf = float(b.conf[0])
                    coco_cls = int(b.cls[0])
                    if coco_cls not in COCO_TO_CUSTOM_MAP:
                        continue
                    # Drop tiny noise boxes
                    if (x2 - x1) < 24 or (y2 - y1) < 22:
                        continue
                    # Drop non-road sky false positives
                    if video_path.name == "traffic.mp4" and y2 < TRAFFIC_MAX_TOP_Y:
                        stats["fp_removed"] += 1
                        continue
                    if "131232" in video_path.name and y2 < CITY_PORTRAIT_MAX_TOP_Y:
                        stats["fp_removed"] += 1
                        continue
                    # Drop verified VMS sign false positive in traffic1.mp4
                    if is_in_fp_zone((x1, y1, x2, y2), video_path.name):
                        stats["fp_removed"] += 1
                        continue
                    # Relabel flat SUVs/hatchbacks mistakenly tagged as truck by teacher
                    cls_id = COCO_TO_CUSTOM_MAP[coco_cls]
                    if video_path.name == "traffic1.mp4":
                        aspect_ratio = (y2 - y1) / max(1.0, (x2 - x1))
                        if cls_id == 3 and aspect_ratio < 0.96:
                            cls_id = 0
                            stats["aspect_relabels_applied"] += 1
                        elif cls_id == 1 and aspect_ratio < 0.85:
                            cls_id = 0
                            stats["aspect_relabels_applied"] += 1

                    # Keep urban jeepneys consistent with truck class when bus samples are absent
                    if "131232" in video_path.name and cls_id == 2:
                        cls_id = 3
                        stats["aspect_relabels_applied"] += 1

                    raw_dets.append({
                        "cls": cls_id,
                        "conf": conf,
                        "box": (x1, y1, x2, y2),
                    })

            clean_dets = class_agnostic_nms(raw_dets, iou_thresh=0.50)
            stats["dups_removed"] += len(raw_dets) - len(clean_dets)

            # Cap longest side (keeps both landscape & portrait datasets crisp & CPU-friendly)
            scale = min(1.0, max_side / float(max(w, h)))
            new_w = max(2, int(round(w * scale)))
            new_h = max(2, int(round(h * scale)))
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            stem = f"{video_path.stem}_f{fn:04d}"
            img_path = img_dir / f"{stem}.jpg"
            lbl_path = lbl_dir / f"{stem}.txt"

            cv2.imwrite(str(img_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            lines: list[str] = []
            for d in clean_dets:
                x1, y1, x2, y2 = d["box"]
                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                bw = min(max(bw, 0.0), 1.0)
                bh = min(max(bh, 0.0), 1.0)
                lines.append(f"{d['cls']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                class_counts[CUSTOM_VEHICLE_CLASSES[d["cls"]]] += 1
                stats["boxes"] += 1

            lbl_path.write_text("\n".join(lines), encoding="utf-8")
            stats["images"] += 1

            # Collect letterboxed preview tiles for visual verification
            if len(preview_tiles) < 3 and clean_dets and split_name == "train":
                tile = resized.copy()
                rh, rw = tile.shape[:2]
                color_map = {
                    0: (0, 230, 110),   # car: green
                    1: (255, 190, 0),   # motorcycle: cyan-blue
                    2: (255, 100, 220), # bus: magenta
                    3: (0, 165, 255),   # truck: orange
                }
                for d in clean_dets:
                    x1, y1, x2, y2 = d["box"]
                    tx1, ty1 = int(x1 * rw / w), int(y1 * rh / h)
                    tx2, ty2 = int(x2 * rw / w), int(y2 * rh / h)
                    name = CUSTOM_VEHICLE_CLASSES[d["cls"]]
                    color = color_map.get(d["cls"], (0, 230, 110))
                    cv2.rectangle(tile, (tx1, ty1), (tx2, ty2), color, 2)
                    cv2.putText(
                        tile,
                        f"{name} {d['conf']:.2f}",
                        (tx1, max(16, ty1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                    )
                # Letterbox into 640x360 cleanly (never stretch portrait frames)
                canvas = np.full((360, 640, 3), (18, 22, 30), dtype=np.uint8)
                t_scale = min(640.0 / rw, 360.0 / rh)
                tw, th = int(round(rw * t_scale)), int(round(rh * t_scale))
                small = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
                ox, oy = (640 - tw) // 2, (360 - th) // 2
                canvas[oy:oy + th, ox:ox + tw] = small
                cv2.putText(
                    canvas,
                    f"{stem} ({len(clean_dets)} objs)",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                )
                preview_tiles.append(canvas)

    cap.release()
    stats["class_counts"] = class_counts
    return stats, preview_tiles


def build_dataset() -> None:
    out_root = VEHICLE_DATASET_DIR
    # Clean previous generated labels/images to guarantee fresh consistent split
    for sub in ("images", "labels"):
        sub_path = out_root / sub
        if sub_path.exists():
            import shutil
            shutil.rmtree(sub_path)

    print("[Dataset] Loading teacher model yolo11s.pt for semi-automated annotation...")
    teacher = YOLO("yolo11s.pt")

    all_stats = {}
    all_tiles: list[np.ndarray] = []

    # Auto-discover ALL videos inside datasets/videos/ so adding a new video
    # automatically includes it when rebuilding the dataset.
    discovered_videos = sorted(
        p for p in VIDEOS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    )
    if not discovered_videos:
        raise RuntimeError(f"No videos found in {VIDEOS_DIR}")

    for vp in discovered_videos:
        video_name = vp.name
        cap = cv2.VideoCapture(str(vp))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if total_frames < 10:
            print(f"[Dataset] Skipping {video_name} (too few frames: {total_frames})")
            continue
        # Balanced sample count across videos (36–60 frames per video -> fast & balanced CPU training)
        count = max(36, min(60, max(36, total_frames // 15)))
        splits = split_temporal_indices(total_frames, count)
        print(
            f"[Dataset] {video_name}: {total_frames} frames -> "
            f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
        )
        st, tiles = annotate_and_save(teacher, vp, splits, out_root)
        all_stats[video_name] = st
        all_tiles.extend(tiles)
        print(f"[Dataset] {video_name} stats: {st}")

    # Write data.yaml
    data_yaml = {
        "path": str(out_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CUSTOM_VEHICLE_CLASSES),
        "names": CUSTOM_VEHICLE_CLASSES,
    }
    yaml_path = out_root / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    # Save dataset summary metadata
    summary_path = out_root / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)

    # Build visual verification contact sheet
    if all_tiles:
        cols = 3
        rows = (len(all_tiles) + cols - 1) // cols
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        while len(all_tiles) < rows * cols:
            all_tiles.append(blank)
        grid_rows = [
            np.hstack(all_tiles[r * cols:(r + 1) * cols]) for r in range(rows)
        ]
        grid = np.vstack(grid_rows)
        grid_path = out_root / "sample_labels.jpg"
        cv2.imwrite(str(grid_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"[Dataset] Saved verification contact sheet: {grid_path}")

    print(f"[Dataset] Done! Config written to {yaml_path}")


if __name__ == "__main__":
    build_dataset()
