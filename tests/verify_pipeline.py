"""
Automated Verification Tests for Core System Modules.

Run:
    python -m tests.verify_pipeline
"""

from pathlib import Path
import tempfile

from config import CALIBRATION_DIR, CUSTOM_VEHICLE_MODEL, PLATE_MODEL_PATH
from src.database import (
    create_database,
    export_violations_csv,
    get_violations,
    insert_violation,
    update_violation_plate,
)
from src.speed_estimator import SpeedEstimator
from src.violation_detector import ViolationDetector


def test_homography_speed_math() -> None:
    cal_path = CALIBRATION_DIR / "traffic1_calibration.json"
    assert cal_path.exists(), "traffic1_calibration.json missing"
    est = SpeedEstimator(fps=50.0, calibration_path=cal_path)

    # Simulate a car travelling 27.0m (half of 54m zone) in 1.0 second (50 frames)
    # Exact speed = 27 m/s * 3.6 = 97.2 km/h
    # Compute pixel coords along straight centerline (approx x=979..1288, y=565..850.6)
    res_last = None
    for step in range(25):
        fn = step * 2  # 0..48 frames
        frac = fn / 100.0  # 0..0.48 of 54m
        px = 979.0 + frac * (1288.0 - 979.0)
        py = 565.0 + frac * (850.6 - 565.0)
        res_last = est.update(track_id=1, x=px, y=py, frame_number=fn)

    assert res_last is not None
    assert res_last["valid"] is True
    assert 75.0 <= res_last["speed_kmh"] <= 125.0, f"Unexpected homography speed: {res_last}"
    print(f"[PASS] Homography speed test: simulated 97.2 km/h -> estimated {res_last['speed_kmh']} km/h")


def test_violation_persistence_and_dedup() -> None:
    vd = ViolationDetector(speed_limit=90.0, required_frames=4)
    # Below limit -> never triggers
    for _ in range(10):
        assert vd.check_violation(1, 80.0, valid=True) is False
    # Above limit for 3 frames -> not yet triggered
    assert vd.check_violation(2, 105.0, valid=True) is False
    assert vd.check_violation(2, 106.0, valid=True) is False
    assert vd.check_violation(2, 107.0, valid=True) is False
    # 4th frame -> triggers ONCE
    assert vd.check_violation(2, 108.0, valid=True) is True
    # 5th+ frame -> deduplicated (False)
    assert vd.check_violation(2, 110.0, valid=True) is False
    assert vd.is_violator(2) is True
    print("[PASS] Violation persistence & deduplication test passed")


def test_database_and_csv() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_p = Path(tmp) / "test.db"
        csv_p = Path(tmp) / "test.csv"
        create_database(reset=True, db_path=db_p)
        row_id = insert_violation(
            track_id=42,
            vehicle_number="Unreadable",
            speed=108.5,
            speed_limit=90.0,
            frame_number=310,
            evidence_path="output/evidence/test.jpg",
            vehicle_class="car",
            lane="Lane 1",
            video_timestamp="00:06.2",
            video_source="traffic1.mp4",
            db_path=db_p,
        )
        assert row_id == 1
        update_violation_plate(42, "AB12CDE", 0.89, video_source="traffic1.mp4", db_path=db_p)
        rows = get_violations(db_path=db_p)
        assert len(rows) == 1
        assert rows[0]["vehicle_number"] == "AB12CDE"
        assert rows[0]["excess_speed"] == 18.5
        export_violations_csv(csv_path=csv_p, db_path=db_p)
        lines = csv_p.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2 and "AB12CDE" in lines[1]
    print("[PASS] SQLite CRUD & CSV export test passed")


def test_model_weights_present() -> None:
    assert PLATE_MODEL_PATH.exists(), f"Missing plate detector: {PLATE_MODEL_PATH}"
    if CUSTOM_VEHICLE_MODEL.exists():
        print(f"[PASS] Custom vehicle model found: {CUSTOM_VEHICLE_MODEL} ({CUSTOM_VEHICLE_MODEL.stat().st_size:,} bytes)")
    else:
        print("[WARN] Custom vehicle model not trained yet.")
    print(f"[PASS] Plate detector model found: {PLATE_MODEL_PATH} ({PLATE_MODEL_PATH.stat().st_size:,} bytes)")


def test_aspect_ratio_guardrail() -> None:
    """Verify landscape calibration is rejected for portrait video and safe ROI fits inside frame."""
    cal_path = CALIBRATION_DIR / "traffic_calibration.json"
    est = SpeedEstimator(
        fps=30.0,
        calibration_path=cal_path,
        pixels_per_meter=18.0,
        frame_size=(1080, 1920),
    )
    assert est.calibration_mode == "linear_fallback", f"Expected fallback, got {est.calibration_mode}"
    assert est.roi_polygon is not None
    xs = est.roi_polygon[:, 0, 0]
    ys = est.roi_polygon[:, 0, 1]
    assert xs.min() >= 0 and xs.max() < 1080 and ys.min() >= 0 and ys.max() < 1920
    print("[PASS] Aspect-ratio mismatch guardrail test passed (no off-screen diagonal ROI)")


def test_all_calibration_jsons() -> None:
    """Verify every calibration JSON loads cleanly with invertible homography and in-bounds ROI."""
    import json
    cal_files = sorted(CALIBRATION_DIR.glob("*_calibration.json"))
    assert len(cal_files) >= 2, "Expected calibration JSON files"
    for cf in cal_files:
        data = json.loads(cf.read_text(encoding="utf-8"))
        fw, fh = int(data["frame_width"]), int(data["frame_height"])
        est = SpeedEstimator(fps=float(data["fps"]), calibration_path=cf, frame_size=(fw, fh))
        assert est.calibration_mode == "homography", f"{cf.name} failed homography load"
        assert est.roi_polygon is not None
        xs = est.roi_polygon[:, 0, 0]
        ys = est.roi_polygon[:, 0, 1]
        assert xs.min() >= 0 and xs.max() < fw and ys.min() >= 0 and ys.max() < fh, (
            f"{cf.name} ROI out of bounds ({fw}x{fh})"
        )
        print(f"[PASS] Calibration valid: {cf.name} ({fw}x{fh}, {data['total_width_m']}m x {data['zone_length_m']}m)")


if __name__ == "__main__":
    test_homography_speed_math()
    test_violation_persistence_and_dedup()
    test_database_and_csv()
    test_aspect_ratio_guardrail()
    test_all_calibration_jsons()
    test_model_weights_present()
    print("\nAll verification checks passed!")
