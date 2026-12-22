"""
Perspective Homography Real-World Speed Estimation Engine.

Converts pixel ground-contact points (bottom-center of vehicle bounding box)
to real-world road-plane coordinates in meters using a 3x3 homography matrix,
then computes smoothed vehicle speed in km/h over a sliding frame window.
"""

from collections import deque
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class SpeedEstimator:
    """Estimates real-world vehicle speed using calibrated perspective homography."""

    def __init__(
        self,
        fps: float,
        calibration_path: str | Path | None = None,
        pixels_per_meter: float | None = None,
        frame_size: tuple[int, int] | None = None,
        window_frames: int = 12,
        ema_alpha: float = 0.35,
        max_speed_kmh: float = 220.0,
        min_displacement_m: float = 0.05,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"FPS must be positive, got {fps}")

        self.fps = float(fps)
        self.frame_size = frame_size  # (width, height)
        self.window_frames = max(3, int(window_frames))
        self.ema_alpha = float(ema_alpha)
        self.max_speed_kmh = float(max_speed_kmh)
        self.min_displacement_m = float(min_displacement_m)

        # Calibration state
        self.calibration: dict[str, Any] | None = None
        self.homography: np.ndarray | None = None
        self.roi_polygon: np.ndarray | None = None
        self.lane_width_m: float = 3.65
        self.num_lanes: int = 2
        self.pixels_per_meter: float | None = pixels_per_meter
        self.calibration_mode: str = "uncalibrated"

        if calibration_path is not None and Path(calibration_path).exists():
            loaded = self.load_calibration(calibration_path, frame_size=frame_size)
            if not loaded:
                if pixels_per_meter is not None and pixels_per_meter > 0:
                    self.calibration_mode = "linear_fallback"
                    self.roi_polygon = self._build_default_roi(frame_size)
                else:
                    raise RuntimeError(f"Invalid calibration for video dimensions: {calibration_path}")
        elif pixels_per_meter is not None and pixels_per_meter > 0:
            self.calibration_mode = "linear_fallback"
            self.roi_polygon = self._build_default_roi(frame_size)
        else:
            raise ValueError("Provide a valid calibration_path or positive pixels_per_meter.")

        # Per-track state
        self.position_history: dict[int, deque[tuple[int, float, float]]] = {}
        self.smoothed_speeds: dict[int, float] = {}
        self.max_speeds: dict[int, float] = {}
        self.raw_speed_samples: dict[int, list[float]] = {}

    @staticmethod
    def _build_default_roi(frame_size: tuple[int, int] | None) -> np.ndarray | None:
        if frame_size is None:
            return None
        fw, fh = frame_size
        return np.int32([
            [int(fw * 0.15), int(fh * 0.45)],
            [int(fw * 0.85), int(fh * 0.45)],
            [int(fw * 0.95), int(fh * 0.92)],
            [int(fw * 0.05), int(fh * 0.92)],
        ]).reshape((-1, 1, 2))

    def load_calibration(
        self,
        calibration_path: str | Path,
        frame_size: tuple[int, int] | None = None,
    ) -> bool:
        """
        Load 4-point image-to-world homography calibration from JSON.
        Rejects mismatched aspect ratios (e.g. landscape calibration applied to portrait video),
        scales cleanly if same aspect ratio differs in resolution, and verifies matrix invertibility.
        """
        with open(calibration_path, "r", encoding="utf-8") as f:
            cal = json.load(f)

        cal_w = float(cal.get("frame_width", 0))
        cal_h = float(cal.get("frame_height", 0))
        sx = sy = 1.0

        if frame_size is not None and cal_w > 0 and cal_h > 0:
            vid_w, vid_h = float(frame_size[0]), float(frame_size[1])
            cal_ar = cal_w / cal_h
            vid_ar = vid_w / vid_h
            if abs(cal_ar - vid_ar) / max(1e-6, cal_ar) > 0.12:
                print(
                    f"[SpeedEstimator] WARNING: Skipping {Path(calibration_path).name} "
                    f"(aspect mismatch: cal {int(cal_w)}x{int(cal_h)} vs video {int(vid_w)}x{int(vid_h)})."
                )
                return False
            sx = vid_w / cal_w
            sy = vid_h / cal_h

        src = np.float32(cal["image_points"]) * np.float32([sx, sy])
        dst = np.float32(cal["world_points_m"])
        if src.shape != (4, 2) or dst.shape != (4, 2):
            return False

        H, _ = cv2.findHomography(src, dst)
        if H is None or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
            print(f"[SpeedEstimator] WARNING: Degenerate homography in {Path(calibration_path).name}.")
            return False

        self.calibration = cal
        self.homography = H
        self.lane_width_m = float(cal.get("lane_width_m", 3.65))
        self.num_lanes = int(cal.get("num_lanes", 2))
        if "roi_polygon" in cal:
            roi_pts = np.float32(cal["roi_polygon"]) * np.float32([sx, sy])
            if frame_size is not None:
                roi_pts[:, 0] = np.clip(roi_pts[:, 0], 0, frame_size[0] - 1)
                roi_pts[:, 1] = np.clip(roi_pts[:, 1], 0, frame_size[1] - 1)
            self.roi_polygon = np.int32(np.round(roi_pts)).reshape((-1, 1, 2))
        self.calibration_mode = "homography"
        return True

    def is_in_roi(self, x: float, y: float) -> bool:
        """Return True if pixel point lies inside the calibrated measurement zone."""
        if self.roi_polygon is None:
            return True
        return cv2.pointPolygonTest(self.roi_polygon, (float(x), float(y)), False) >= 0

    def pixel_to_world(self, x: float, y: float) -> tuple[float, float]:
        """Transform pixel coordinates (x, y) to road-plane coordinates (X_m, Y_m)."""
        if self.homography is not None:
            pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(pt, self.homography)[0, 0]
            return float(transformed[0]), float(transformed[1])
        assert self.pixels_per_meter is not None
        return float(x) / self.pixels_per_meter, float(y) / self.pixels_per_meter

    def get_lane(self, world_x: float) -> str:
        """Return human-readable lane label based on world X coordinate (meters)."""
        if self.calibration_mode != "homography":
            return "Uncalibrated"
        if world_x < -0.5 or world_x > self.num_lanes * self.lane_width_m + 0.5:
            return "Outer/Side"
        lane_idx = int(max(0, min(self.num_lanes - 1, world_x // self.lane_width_m)))
        return f"Lane {lane_idx + 1}"

    def update(
        self,
        track_id: int,
        x: float,
        y: float,
        frame_number: int,
    ) -> dict[str, Any]:
        """
        Update vehicle position and compute smoothed real-world speed.

        Returns a dict containing:
          - speed_kmh: smoothed speed estimate (km/h)
          - max_speed_kmh: peak smoothed speed seen for this track
          - raw_speed_kmh: unsmoothed window speed (km/h)
          - in_roi: whether the vehicle ground point is inside the ROI zone
          - world_x_m, world_y_m: real-world coordinates in meters
          - lane: detected lane name
          - valid: True once enough frames exist for a reliable speed estimate
        """
        in_roi = self.is_in_roi(x, y)
        wx, wy = self.pixel_to_world(x, y)
        lane = self.get_lane(wx)

        if not in_roi:
            # Return last known smoothed speed without polluting history outside ROI
            last_speed = self.smoothed_speeds.get(track_id, 0.0)
            return {
                "speed_kmh": round(last_speed, 1),
                "max_speed_kmh": round(self.max_speeds.get(track_id, 0.0), 1),
                "raw_speed_kmh": 0.0,
                "in_roi": False,
                "world_x_m": round(wx, 2),
                "world_y_m": round(wy, 2),
                "lane": lane,
                "valid": False,
            }

        history = self.position_history.setdefault(
            track_id, deque(maxlen=self.window_frames)
        )
        history.append((frame_number, wx, wy))

        # Need at least 4 frames of history to suppress single-frame bounding-box jitter
        if len(history) < 4:
            return {
                "speed_kmh": round(self.smoothed_speeds.get(track_id, 0.0), 1),
                "max_speed_kmh": round(self.max_speeds.get(track_id, 0.0), 1),
                "raw_speed_kmh": 0.0,
                "in_roi": True,
                "world_x_m": round(wx, 2),
                "world_y_m": round(wy, 2),
                "lane": lane,
                "valid": False,
            }

        f0, x0, y0 = history[0]
        f1, x1, y1 = history[-1]
        frame_diff = f1 - f0

        if frame_diff <= 0:
            return {
                "speed_kmh": round(self.smoothed_speeds.get(track_id, 0.0), 1),
                "max_speed_kmh": round(self.max_speeds.get(track_id, 0.0), 1),
                "raw_speed_kmh": 0.0,
                "in_roi": True,
                "world_x_m": round(wx, 2),
                "world_y_m": round(wy, 2),
                "lane": lane,
                "valid": False,
            }

        distance_m = math.hypot(x1 - x0, y1 - y0)
        elapsed_s = frame_diff / self.fps

        if distance_m < self.min_displacement_m:
            raw_speed_kmh = 0.0
        else:
            raw_speed_kmh = (distance_m / elapsed_s) * 3.6

        # Reject physically implausible tracking jumps / ID switches
        if raw_speed_kmh > self.max_speed_kmh:
            last_speed = self.smoothed_speeds.get(track_id, 0.0)
            return {
                "speed_kmh": round(last_speed, 1),
                "max_speed_kmh": round(self.max_speeds.get(track_id, 0.0), 1),
                "raw_speed_kmh": round(raw_speed_kmh, 1),
                "in_roi": True,
                "world_x_m": round(wx, 2),
                "world_y_m": round(wy, 2),
                "lane": lane,
                "valid": False,
            }

        # Exponential Moving Average smoothing
        if track_id not in self.smoothed_speeds:
            smoothed = raw_speed_kmh
        else:
            smoothed = (
                self.ema_alpha * raw_speed_kmh
                + (1.0 - self.ema_alpha) * self.smoothed_speeds[track_id]
            )

        self.smoothed_speeds[track_id] = smoothed
        if len(history) >= min(6, self.window_frames):
            prev_max = self.max_speeds.get(track_id, 0.0)
            self.max_speeds[track_id] = max(prev_max, smoothed)
            self.raw_speed_samples.setdefault(track_id, []).append(smoothed)

        return {
            "speed_kmh": round(smoothed, 1),
            "max_speed_kmh": round(self.max_speeds.get(track_id, smoothed), 1),
            "raw_speed_kmh": round(raw_speed_kmh, 1),
            "in_roi": True,
            "world_x_m": round(wx, 2),
            "world_y_m": round(wy, 2),
            "lane": lane,
            "valid": len(history) >= min(6, self.window_frames),
        }

    def calculate_speed(self, track_id: int, x: float, y: float, frame_number: int = 0) -> float:
        """Backwards-compatible wrapper returning smoothed speed in km/h."""
        return float(self.update(track_id, x, y, frame_number)["speed_kmh"])

    def get_track_summary(self) -> dict[int, dict[str, float]]:
        """Return summary statistics (avg, max) per tracked vehicle."""
        summary: dict[int, dict[str, float]] = {}
        for tid, samples in self.raw_speed_samples.items():
            if samples:
                summary[tid] = {
                    "avg_speed_kmh": round(float(np.mean(samples)), 1),
                    "median_speed_kmh": round(float(np.median(samples)), 1),
                    "max_speed_kmh": round(float(self.max_speeds.get(tid, max(samples))), 1),
                    "samples": len(samples),
                }
        return summary
