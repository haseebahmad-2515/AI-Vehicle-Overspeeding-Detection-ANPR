"""
Automated Number Plate Recognition (ANPR) Module.

Two-stage pipeline:
  1. Fine-tuned YOLO11n License Plate Detector run on *vehicle crops*
     (dramatically higher recall than full-frame detection).
  2. Enhanced OpenCV preprocessing + EasyOCR with alphanumeric allowlist
     and multi-frame best-confidence voting per tracked vehicle ID.
"""

from pathlib import Path
import re
from typing import Any

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO


class PlateRecognizer:
    """Detects and reads license plates from cropped vehicle images."""

    ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.25,
        min_vehicle_width: int = 95,
        min_vehicle_height: int = 75,
        min_chars: int = 4,
        max_chars: int = 10,
        device: str = "cpu",
    ) -> None:
        self.model_path = str(model_path)
        self.conf_threshold = float(conf_threshold)
        self.min_vehicle_width = int(min_vehicle_width)
        self.min_vehicle_height = int(min_vehicle_height)
        self.min_chars = int(min_chars)
        self.max_chars = int(max_chars)
        self.device = device

        print(f"[ANPR] Loading plate detection model: {self.model_path}")
        self.model = YOLO(self.model_path)

        print("[ANPR] Initializing EasyOCR reader (CPU)...")
        self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)

        # Best result per track_id: {"text": str, "conf": float, "plate_img": ndarray}
        self.best_reads: dict[int, dict[str, Any]] = {}
        self.recognized_plates: dict[int, str] = {}

    @staticmethod
    def preprocess_plate(plate_crop: np.ndarray) -> list[np.ndarray]:
        """Generate enhanced grayscale variants for robust OCR reading."""
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        scale = max(2.5, 220.0 / max(1, w))
        upscaled = cv2.resize(
            gray,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
        denoised = cv2.bilateralFilter(upscaled, 7, 50, 50)

        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        enhanced = clahe.apply(denoised)

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        sharpened = cv2.filter2D(enhanced, -1, kernel)

        _, otsu = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return [sharpened, otsu]

    def _clean_text(self, raw_text: str) -> str:
        cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        return cleaned

    def recognize_vehicle(
        self,
        frame: np.ndarray,
        track_id: int,
        vehicle_box: list[float],
    ) -> dict[str, Any] | None:
        """
        Attempt license plate detection & OCR inside a single vehicle bounding box.
        Updates best_reads[track_id] if a higher-confidence read is achieved.
        Returns the best read dict (or None if no plate found yet).
        """
        # Skip if we already have a very confident read
        existing = self.best_reads.get(track_id)
        if existing and existing["conf"] >= 0.72 and len(existing["text"]) >= 6:
            return existing

        h, w = frame.shape[:2]
        vx1, vy1, vx2, vy2 = map(int, vehicle_box)
        vx1 = max(0, vx1)
        vy1 = max(0, vy1)
        vx2 = min(w, vx2)
        vy2 = min(h, vy2)

        crop_w = vx2 - vx1
        crop_h = vy2 - vy1
        if crop_w < self.min_vehicle_width or crop_h < self.min_vehicle_height:
            return existing

        vehicle_crop = frame[vy1:vy2, vx1:vx2]
        if vehicle_crop.size == 0:
            return existing

        results = self.model.predict(
            vehicle_crop,
            imgsz=320,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )

        best_candidate: dict[str, Any] | None = None
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                continue

            # Sort detected plates by confidence descending
            boxes = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            order = sorted(range(len(confs)), key=lambda i: confs[i], reverse=True)

            for idx in order[:2]:
                px1, py1, px2, py2 = map(int, boxes[idx])
                det_conf = float(confs[idx])
                pad_x = max(2, int((px2 - px1) * 0.08))
                pad_y = max(2, int((py2 - py1) * 0.14))

                cx1 = max(0, px1 - pad_x)
                cy1 = max(0, py1 - pad_y)
                cx2 = min(crop_w, px2 + pad_x)
                cy2 = min(crop_h, py2 + pad_y)
                plate_crop = vehicle_crop[cy1:cy2, cx1:cx2]
                if plate_crop.size == 0 or plate_crop.shape[1] < 24:
                    continue

                variants = self.preprocess_plate(plate_crop)
                for var_img in variants:
                    ocr_out = self.reader.readtext(
                        var_img,
                        allowlist=self.ALLOWLIST,
                        detail=1,
                        paragraph=False,
                    )
                    if not ocr_out:
                        continue
                    joined = "".join(item[1] for item in ocr_out)
                    text = self._clean_text(joined)
                    ocr_conf = float(np.mean([item[2] for item in ocr_out]))
                    combined_conf = 0.4 * det_conf + 0.6 * ocr_conf

                    if self.min_chars <= len(text) <= self.max_chars:
                        # Favor full-length plates over shorter high-conf fragments
                        len_bonus = 0.80 + 0.20 * min(len(text), 7) / 7.0
                        score = combined_conf * len_bonus
                        if best_candidate is None or score > best_candidate["score"]:
                            best_candidate = {
                                "text": text,
                                "conf": round(combined_conf, 3),
                                "score": round(score, 4),
                                "det_conf": round(det_conf, 3),
                                "ocr_conf": round(ocr_conf, 3),
                                "plate_img": plate_crop.copy(),
                                "updated": True,
                            }

        if best_candidate is not None:
            prev_score = existing.get("score", existing["conf"]) if existing else -1.0
            if existing is None or best_candidate["score"] > prev_score:
                self.best_reads[track_id] = best_candidate
                self.recognized_plates[track_id] = best_candidate["text"]
                return best_candidate

        if existing is not None:
            existing_copy = dict(existing)
            existing_copy["updated"] = False
            return existing_copy
        return None

    def recognize(
        self,
        frame: np.ndarray,
        vehicle_boxes: dict[int, list[float]],
    ) -> dict[int, str]:
        """Batch helper returning {track_id: plate_text}."""
        for track_id, box in vehicle_boxes.items():
            self.recognize_vehicle(frame, track_id, box)
        return dict(self.recognized_plates)
