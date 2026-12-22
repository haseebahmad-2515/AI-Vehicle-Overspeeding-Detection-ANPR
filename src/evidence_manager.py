"""
Evidence Image Manager.

Handles saving annotated full-frame violation evidence, cropped vehicle photos,
and cropped license plate images with clean relative paths for dashboard display.
"""

from pathlib import Path
import cv2
import numpy as np

from config import EVIDENCE_DIR, PLATE_CROPS_DIR, VEHICLE_CROPS_DIR, BASE_DIR, ensure_directories


def _rel_path(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


class EvidenceManager:
    """Saves structured visual evidence for every confirmed overspeeding event."""

    def __init__(self) -> None:
        ensure_directories()

    def save_full_evidence(
        self,
        annotated_frame: np.ndarray,
        track_id: int,
        frame_number: int,
    ) -> str:
        path = EVIDENCE_DIR / f"track_{track_id}_frame_{frame_number}.jpg"
        cv2.imwrite(str(path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return _rel_path(path)

    def save_vehicle_crop(
        self,
        frame: np.ndarray,
        box: list[float],
        track_id: int,
        frame_number: int,
        padding: int = 12,
    ) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, box)
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return ""
        path = VEHICLE_CROPS_DIR / f"track_{track_id}_veh_{frame_number}.jpg"
        cv2.imwrite(str(path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        return _rel_path(path)

    def save_plate_crop(
        self,
        plate_img: np.ndarray,
        track_id: int,
        frame_number: int,
    ) -> str:
        if plate_img is None or plate_img.size == 0:
            return ""
        # Upscale tiny plate crops slightly so they look crisp in the dashboard
        h, w = plate_img.shape[:2]
        if w < 180:
            scale = 2.0
            plate_img = cv2.resize(
                plate_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
            )
        path = PLATE_CROPS_DIR / f"track_{track_id}_plate_{frame_number}.jpg"
        cv2.imwrite(str(path), plate_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return _rel_path(path)
