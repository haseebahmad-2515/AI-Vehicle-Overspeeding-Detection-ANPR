"""
Camera calibration and homography verification utilities.
Generates calibration JSONs and side-by-side Bird's-Eye View (BEV)
verification images for the traffic videos in datasets/videos/.
"""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import CALIBRATION_DIR, VIDEOS_DIR, ensure_directories


DEFAULT_CALIBRATIONS: dict[str, dict[str, Any]] = {
    "traffic1.mp4": {
        "video_name": "traffic1.mp4",
        "description": (
            "UK 2-lane motorway carriageway (50 FPS, 1920x1080). "
            "Calibrated using TSRGD Diagram 1005.1 lane width (3.65m x 2 = 7.30m) "
            "and 6 dashed-line cycles (9.0m module = 54.0m)."
        ),
        "fps": 50.0,
        "frame_width": 1920,
        "frame_height": 1080,
        "reference_standard": "UK TSRGD Diagram 1005.1 (3.65m lanes, 9.0m dash cycle)",
        "num_lanes": 2,
        "lane_width_m": 3.65,
        "total_width_m": 7.30,
        "zone_length_m": 54.0,
        "speed_limit_kmh": 90.0,
        "direction": "approaching",
        "image_points": [
            [518.0, 565.0],
            [1455.0, 565.0],
            [1911.0, 850.6],
            [668.0, 850.6],
        ],
        "world_points_m": [
            [0.0, 0.0],
            [7.30, 0.0],
            [7.30, 54.0],
            [0.0, 54.0],
        ],
        "roi_polygon": [
            [450, 495],
            [1420, 495],
            [1919, 1040],
            [690, 1040],
        ],
    },
    "traffic.mp4": {
        "video_name": "traffic.mp4",
        "description": (
            "European 2-lane motorway left carriageway (25 FPS, 3840x2160). "
            "Calibrated using German RMS Autobahn standard (3.75m lanes = 7.50m total width) "
            "and ~3.6 dashed-line cycles (18.0m module = 65.0m zone length)."
        ),
        "fps": 25.0,
        "frame_width": 3840,
        "frame_height": 2160,
        "reference_standard": "European RMS Autobahn (3.75m lanes, 18.0m dash cycle)",
        "num_lanes": 2,
        "lane_width_m": 3.75,
        "total_width_m": 7.50,
        "zone_length_m": 65.0,
        "speed_limit_kmh": 120.0,
        "direction": "approaching",
        "image_points": [
            [1155.0, 1052.0],
            [1710.0, 1052.0],
            [1748.0, 1935.0],
            [325.0, 1935.0],
        ],
        "world_points_m": [
            [0.0, 0.0],
            [7.50, 0.0],
            [7.50, 65.0],
            [0.0, 65.0],
        ],
        "roi_polygon": [
            [1100, 940],
            [1725, 940],
            [1765, 2060],
            [250, 2060],
        ],
    },
    "131232-749706873 (1).mp4": {
        "video_name": "131232-749706873 (1).mp4",
        "description": (
            "Urban multi-lane arterial carriageway (portrait 1080x1920, 29.92 FPS). "
            "Inner 3 dashed-divider lanes (L1->L4) calibrated using DPWH urban standard "
            "(3.0m lanes = 9.0m width) and 5 uniform dashed-line cycles (9.0m module = 45.0m). "
            "ROI extends across all 5 main carriageway lanes inside the curb."
        ),
        "fps": 29.917,
        "frame_width": 1080,
        "frame_height": 1920,
        "reference_standard": "Urban arterial DPWH standard (3.0m lanes, 9.0m dash cycle, 1:2 ratio)",
        "num_lanes": 3,
        "lane_width_m": 3.0,
        "total_width_m": 9.0,
        "zone_length_m": 45.0,
        "speed_limit_kmh": 40.0,
        "direction": "approaching",
        "image_points": [
            [512.6, 1175.0],
            [717.1, 1175.0],
            [834.3, 1645.0],
            [189.7, 1645.0],
        ],
        "world_points_m": [
            [0.0, 0.0],
            [9.0, 0.0],
            [9.0, 45.0],
            [0.0, 45.0],
        ],
        "roi_polygon": [
            [435, 1175],
            [785, 1175],
            [1035, 1690],
            [20, 1690],
        ],
    },
}


def load_calibration(calibration_path: str | Path) -> dict[str, Any]:
    with open(calibration_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_calibration(calibration: dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=2)


def build_bev_verification_image(
    calibration: dict[str, Any],
    video_path: Path,
    output_path: Path,
    sample_frame_idx: int | None = None,
) -> bool:
    """Create a side-by-side image showing camera view + Bird's-Eye View homography."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if sample_frame_idx is None:
        sample_frame_idx = min(280, max(0, total // 10))
    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return False

    src = np.float32(calibration["image_points"])
    world = np.float32(calibration["world_points_m"])
    roi = np.int32(calibration["roi_polygon"]).reshape((-1, 1, 2))
    zone_len = float(calibration["zone_length_m"])
    scale = 2 if frame.shape[1] > 2000 else 1

    overlay = frame.copy()
    poly = src.astype(np.int32).reshape((-1, 1, 2))
    fill = frame.copy()
    cv2.fillPoly(fill, [poly], (0, 220, 120))
    overlay = cv2.addWeighted(fill, 0.20, overlay, 0.80, 0)
    cv2.polylines(overlay, [poly], True, (0, 255, 130), 3 * scale)
    cv2.polylines(overlay, [roi], True, (0, 200, 255), 2 * scale)

    for i, pt in enumerate(src):
        px, py = int(pt[0]), int(pt[1])
        cv2.circle(overlay, (px, py), 8 * scale, (0, 60, 255), -1)
        label = f"P{i+1} ({world[i][0]:.1f}m, {world[i][1]:.0f}m)"
        tx = max(10, min(frame.shape[1] - 260 * scale, px + 10 * scale))
        ty = max(35 * scale, py - 10 * scale)
        cv2.putText(
            overlay,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65 * scale,
            (0, 0, 0),
            4 * scale,
        )
        cv2.putText(
            overlay,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65 * scale,
            (0, 255, 255),
            2 * scale,
        )

    cv2.putText(
        overlay,
        f"Green: Calibrated Homography Plane ({calibration['total_width_m']}m x {zone_len:.0f}m) | Yellow: ROI Zone",
        (25 * scale, 45 * scale),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7 * scale,
        (255, 255, 255),
        2 * scale,
    )

    # Bird's-Eye View warp
    bev_w, bev_h = 360, 720
    margin = 45
    dst = np.float32([
        [margin, margin],
        [bev_w - margin, margin],
        [bev_w - margin, bev_h - margin],
        [margin, bev_h - margin],
    ])
    H, _ = cv2.findHomography(src, dst)
    bev = cv2.warpPerspective(frame, H, (bev_w, bev_h))

    for frac in np.linspace(0, 1, 7):
        y = int(margin + frac * (bev_h - 2 * margin))
        cv2.line(bev, (margin, y), (bev_w - margin, y), (0, 255, 255), 1)
        cv2.putText(
            bev,
            f"{frac * zone_len:.0f}m",
            (4, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
        )
    mid_x = bev_w // 2
    cv2.line(bev, (mid_x, margin), (mid_x, bev_h - margin), (0, 255, 130), 2)
    cv2.putText(bev, "Bird's-Eye View", (92, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    target_w = int(overlay.shape[1] * (bev_h / overlay.shape[0]))
    left = cv2.resize(overlay, (target_w, bev_h))
    combined = np.hstack([left, bev])
    cv2.imwrite(str(output_path), combined)
    return True


def generate_default_calibrations() -> None:
    """Write calibration JSONs and verification images for all default videos."""
    ensure_directories()
    for video_name, cal in DEFAULT_CALIBRATIONS.items():
        json_path = CALIBRATION_DIR / f"{Path(video_name).stem}_calibration.json"
        save_calibration(cal, json_path)
        video_path = VIDEOS_DIR / video_name
        if video_path.exists():
            out_img = CALIBRATION_DIR / f"{Path(video_name).stem}_homography_check.jpg"
            if video_name == "traffic1.mp4":
                idx = 280
            elif video_name == "traffic.mp4":
                idx = 100
            else:
                idx = 60
            ok = build_bev_verification_image(cal, video_path, out_img, sample_frame_idx=idx)
            print(f"[Calibration] {video_name} -> {json_path.name} (BEV image ok={ok})")


def build_bev_preview_array(
    frame: np.ndarray,
    image_points: list[list[float]],
    roi_polygon: list[list[float]] | None = None,
    zone_length_m: float = 50.0,
    total_width_m: float = 7.5,
) -> np.ndarray:
    """Return an in-memory side-by-side overlay + Bird's-Eye View preview image (BGR)."""
    h, w = frame.shape[:2]
    src = np.float32(image_points)
    scale = max(1, int(round(w / 1400.0)))

    overlay = frame.copy()
    poly = src.astype(np.int32).reshape((-1, 1, 2))
    fill = frame.copy()
    cv2.fillPoly(fill, [poly], (0, 220, 120))
    overlay = cv2.addWeighted(fill, 0.20, overlay, 0.80, 0)
    cv2.polylines(overlay, [poly], True, (0, 255, 130), 3 * scale)
    if roi_polygon:
        roi = np.int32(roi_polygon).reshape((-1, 1, 2))
        cv2.polylines(overlay, [roi], True, (0, 200, 255), 2 * scale)

    for i, pt in enumerate(src):
        px, py = int(pt[0]), int(pt[1])
        cv2.circle(overlay, (px, py), 8 * scale, (0, 60, 255), -1)
        cv2.putText(
            overlay,
            f"P{i+1}",
            (max(8, min(w - 60 * scale, px + 10 * scale)), max(30 * scale, py - 8 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7 * scale,
            (0, 255, 255),
            2 * scale,
        )

    bev_w, bev_h = 340, 680
    margin = 42
    dst = np.float32([
        [margin, margin],
        [bev_w - margin, margin],
        [bev_w - margin, bev_h - margin],
        [margin, bev_h - margin],
    ])
    H, _ = cv2.findHomography(src, dst)
    if H is not None:
        bev = cv2.warpPerspective(frame, H, (bev_w, bev_h))
    else:
        bev = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
        cv2.putText(bev, "Invalid Quad", (70, bev_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    for frac in np.linspace(0, 1, 6):
        y = int(margin + frac * (bev_h - 2 * margin))
        cv2.line(bev, (margin, y), (bev_w - margin, y), (0, 255, 255), 1)
        cv2.putText(
            bev,
            f"{frac * zone_length_m:.0f}m",
            (4, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
        )
    cv2.putText(
        bev,
        f"BEV ({total_width_m:.1f}m x {zone_length_m:.0f}m)",
        (46, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )

    target_w = int(overlay.shape[1] * (bev_h / max(1, overlay.shape[0])))
    left = cv2.resize(overlay, (max(1, target_w), bev_h))
    return np.hstack([left, bev])


if __name__ == "__main__":
    generate_default_calibrations()
