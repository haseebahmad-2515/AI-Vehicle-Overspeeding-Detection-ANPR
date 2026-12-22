"""
AI-Based Vehicle Overspeeding Detection and Automated Number Plate Recognition System
=====================================================================================
End-to-end modular pipeline:
  1. Vehicle Detection     — Custom fine-tuned YOLO11n (or baseline yolo11n.pt)
  2. Vehicle Tracking      — ByteTrack multi-object tracking (persistent IDs)
  3. Speed Estimation      — Calibrated perspective homography + sliding-window EMA smoothing
  4. Violation Detection   — Frame-persistence overspeed rule engine (deduplicated)
  5. ANPR + OCR            — Vehicle-crop YOLO11n plate detector + EasyOCR voting
  6. Evidence & Storage    — Full frame, vehicle crop, plate crop + SQLite + clean CSV
  7. Browser Video Export  — Transcoded H.264 MP4 playable directly in Streamlit

Usage:
    python main.py
    python main.py --video datasets/videos/traffic1.mp4 --speed-limit 90 --reset-db
    python main.py --max-frames 300 --no-anpr
"""

import argparse
import shutil
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from config import (
    ANPR_FRAME_INTERVAL,
    CSV_LOG_PATH,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_DEVICE,
    DEFAULT_IMGSZ,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_OUTPUT_VIDEO,
    DEFAULT_SPEED_LIMIT_KMH,
    DEFAULT_TRACKER,
    DEFAULT_VIDEO,
    EVIDENCE_DIR,
    MIN_PLATE_CHARS,
    MIN_VEHICLE_CROP_HEIGHT,
    MIN_VEHICLE_CROP_WIDTH,
    MAX_PLATE_CHARS,
    PLATE_CONF_THRESHOLD,
    PLATE_CROPS_DIR,
    PLATE_MODEL_PATH,
    REQUIRED_OVERSPEED_FRAMES,
    SPEED_EMA_ALPHA,
    SPEED_WINDOW_FRAMES,
    MAX_PLAUSIBLE_SPEED_KMH,
    MIN_TRACK_DISPLACEMENT_M,
    VEHICLE_CROPS_DIR,
    ensure_directories,
    get_calibration_path_for_video,
    get_default_speed_limit_for_video,
    get_output_video_path,
)
from src.database import (
    create_database,
    export_violations_csv,
    insert_run_summary,
    insert_violation,
    update_violation_max_speed,
    update_violation_plate,
)
from src.evidence_manager import EvidenceManager
from src.speed_estimator import SpeedEstimator
from src.vehicle_detector import load_vehicle_detector
from src.video_processor import (
    draw_hud,
    draw_label_pill,
    format_timestamp,
    get_video_metadata,
    transcode_to_h264,
)
from src.violation_detector import ViolationDetector


def _clear_old_evidence() -> None:
    """Clear previous run's evidence images so gallery always matches active DB."""
    for folder in (EVIDENCE_DIR, VEHICLE_CROPS_DIR, PLATE_CROPS_DIR):
        if folder.exists():
            for f in folder.iterdir():
                if f.is_file():
                    f.unlink(missing_ok=True)


def run_pipeline(
    video_path: str | Path = DEFAULT_VIDEO,
    speed_limit: float | None = None,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    model_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    output_video_path: str | Path | None = None,
    max_frames: int | None = None,
    enable_anpr: bool = True,
    reset_db: bool = True,
    show_roi: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Execute the full overspeeding detection & ANPR pipeline on a traffic video."""
    ensure_directories()
    video_path = Path(video_path)

    # Auto-match speed limit from calibration JSON when not explicitly supplied
    if speed_limit is None:
        speed_limit = get_default_speed_limit_for_video(video_path)
    else:
        speed_limit = float(speed_limit)

    # Save per-video processed file AND mirror to output/processed_video.mp4
    per_video_output = Path(output_video_path) if output_video_path else get_output_video_path(video_path)
    per_video_output.parent.mkdir(parents=True, exist_ok=True)
    mirror_output = DEFAULT_OUTPUT_VIDEO

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    meta = get_video_metadata(video_path)
    fps = float(meta["fps"])
    total_frames = int(meta["total_frames"])
    target_frames = min(total_frames, int(max_frames)) if max_frames else total_frames

    cal_path = Path(calibration_path) if calibration_path else get_calibration_path_for_video(video_path)
    if cal_path is not None and not cal_path.exists():
        cal_path = None

    print("\n========================================================")
    print("  AI VEHICLE OVERSPEEDING & ANPR PIPELINE")
    print("========================================================")
    print(f"Video        : {video_path.name} ({meta['width']}x{meta['height']} @ {fps:.1f} FPS, {meta['duration_s']}s)")
    print(f"Frames to run: {target_frames}/{total_frames}")
    print(f"Speed limit  : {speed_limit:.1f} km/h")
    print(f"Calibration  : {cal_path.name if cal_path else 'Uncalibrated (safe auto-ROI fallback)'}")
    print(f"Output video : {per_video_output}")

    # Load vehicle detector (prefers custom fine-tuned best.pt)
    vehicle_model, is_custom, classes_filter = load_vehicle_detector(model_path)
    model_name = (
        Path(model_path).name
        if model_path
        else ("models/vehicle_detector/best.pt" if is_custom else "yolo11n.pt")
    )
    model_badge = "CUSTOM YOLO11n" if is_custom else "BASELINE YOLO11n"
    print(f"Vehicle model: {model_name} ({model_badge})")

    # Initialize ANPR
    plate_recognizer = None
    if enable_anpr and PLATE_MODEL_PATH.exists():
        from src.plate_recognition import PlateRecognizer
        plate_recognizer = PlateRecognizer(
            model_path=PLATE_MODEL_PATH,
            conf_threshold=PLATE_CONF_THRESHOLD,
            min_vehicle_width=MIN_VEHICLE_CROP_WIDTH,
            min_vehicle_height=MIN_VEHICLE_CROP_HEIGHT,
            min_chars=MIN_PLATE_CHARS,
            max_chars=MAX_PLATE_CHARS,
            device=DEFAULT_DEVICE,
        )
        print("ANPR status  : ENABLED (YOLO11n plate detector + EasyOCR)")
    else:
        print("ANPR status  : DISABLED")

    # Initialize speed estimator, violation engine, database, evidence manager
    frame_size = (int(meta["width"]), int(meta["height"]))
    speed_estimator = SpeedEstimator(
        fps=fps,
        calibration_path=cal_path,
        pixels_per_meter=18.0,
        frame_size=frame_size,
        window_frames=SPEED_WINDOW_FRAMES,
        ema_alpha=SPEED_EMA_ALPHA,
        max_speed_kmh=MAX_PLAUSIBLE_SPEED_KMH,
        min_displacement_m=MIN_TRACK_DISPLACEMENT_M,
    )
    violation_detector = ViolationDetector(
        speed_limit=speed_limit,
        required_frames=REQUIRED_OVERSPEED_FRAMES,
    )
    # Also guard reset_db so an interrupted run restores the previous working DB & evidence
    from config import DATABASE_PATH
    backup_dir = DATABASE_PATH.parent / ".run_backup"
    if reset_db:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        backup_dir.mkdir(parents=True, exist_ok=True)
        if DATABASE_PATH.exists():
            shutil.copy2(DATABASE_PATH, backup_dir / DATABASE_PATH.name)
        if CSV_LOG_PATH.exists():
            shutil.copy2(CSV_LOG_PATH, backup_dir / CSV_LOG_PATH.name)
        if EVIDENCE_DIR.exists():
            shutil.copytree(EVIDENCE_DIR, backup_dir / "evidence", dirs_exist_ok=True)

    create_database(reset=reset_db)
    if reset_db:
        _clear_old_evidence()
    evidence_mgr = EvidenceManager()

    # Tracking stream
    results = vehicle_model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=DEFAULT_TRACKER,
        imgsz=DEFAULT_IMGSZ,
        device=DEFAULT_DEVICE,
        classes=classes_filter,
        conf=conf_threshold,
        iou=DEFAULT_IOU_THRESHOLD,
        verbose=False,
    )

    video_writer = None
    frame_number = 0
    seen_track_ids: set[int] = set()
    recorded_violations: dict[int, dict] = {}
    plate_map: dict[int, dict] = {}
    start_time = time.time()
    completed_ok = False

    # Clean up any stale interrupted raw temp files
    for stale_raw in (
        per_video_output.with_suffix(".raw.mp4"),
        mirror_output.with_suffix(".raw.mp4"),
    ):
        if stale_raw.exists():
            stale_raw.unlink(missing_ok=True)

    raw_output_path = per_video_output.with_suffix(".raw.mp4")

    try:
        for result in results:
            if max_frames and frame_number >= max_frames:
                break
            frame_number += 1

            original_frame = result.orig_img
            frame = original_frame.copy()
            ts = format_timestamp(frame_number, fps)

            # Draw calibrated ROI measurement zone (or subtle orange uncalibrated zone)
            if show_roi and speed_estimator.roi_polygon is not None:
                roi_color = (0, 210, 255) if speed_estimator.calibration_mode == "homography" else (0, 140, 255)
                cv2.polylines(
                    frame,
                    [speed_estimator.roi_polygon],
                    True,
                    roi_color,
                    3 if max(frame.shape[:2]) > 2200 else 2,
                    cv2.LINE_AA,
                )

            # Extract active tracks
            active_tracks: list[dict] = []
            if result.boxes is not None and result.boxes.id is not None:
                track_ids = result.boxes.id.int().cpu().tolist()
                boxes = result.boxes.xyxy.cpu().tolist()
                confs = result.boxes.conf.cpu().tolist()
                cls_ids = result.boxes.cls.int().cpu().tolist()
                names = result.names

                for tid, box, conf, cid in zip(track_ids, boxes, confs, cls_ids):
                    vclass = names.get(cid, "car").lower()
                    seen_track_ids.add(tid)
                    active_tracks.append({
                        "id": tid,
                        "box": box,
                        "conf": float(conf),
                        "class": vclass,
                    })

            # Process speed, violation, and ANPR per tracked vehicle
            for tr in active_tracks:
                tid = tr["id"]
                x1, y1, x2, y2 = tr["box"]
                vclass = tr["class"]
                cx = (x1 + x2) / 2.0
                by = y2

                sp = speed_estimator.update(tid, cx, by, frame_number)
                speed = sp["speed_kmh"]
                max_speed = sp["max_speed_kmh"]
                lane = sp["lane"]
                in_roi = sp["in_roi"]
                valid = sp["valid"]

                newly_violated = violation_detector.check_violation(tid, speed, valid=valid)
                is_violator = violation_detector.is_violator(tid)

                # Trigger ANPR on approaching violators (or large vehicles in ROI)
                should_run_anpr = (
                    plate_recognizer is not None
                    and (frame_number % ANPR_FRAME_INTERVAL == 0 or newly_violated)
                    and (is_violator or (in_roi and (x2 - x1) >= 150))
                )
                if should_run_anpr:
                    read = plate_recognizer.recognize_vehicle(original_frame, tid, tr["box"])
                    if read is not None:
                        # Prefer higher length-weighted OCR score over short fragments
                        prev_read = plate_map.get(tid)
                        new_score = read.get("score", read["conf"])
                        prev_score = prev_read.get("score", prev_read["conf"]) if prev_read else -1.0
                        is_better = prev_read is None or (
                            read.get("updated") and new_score > prev_score
                        )
                        if is_better:
                            plate_map[tid] = read
                            if tid in recorded_violations:
                                # Save improved crops & update SQLite record
                                p_crop_path = evidence_mgr.save_plate_crop(
                                    read["plate_img"], tid, frame_number
                                )
                                v_crop_path = evidence_mgr.save_vehicle_crop(
                                    original_frame, tr["box"], tid, frame_number
                                )
                                update_violation_plate(
                                    track_id=tid,
                                    vehicle_number=read["text"],
                                    plate_confidence=read["conf"],
                                    plate_crop_path=p_crop_path,
                                    vehicle_crop_path=v_crop_path,
                                    video_source=video_path.name,
                                )
                                recorded_violations[tid]["plate"] = read["text"]
                                print(f"  [ANPR UPDATE] ID {tid} -> {read['text']} ({read['conf']:.2f})")

                # Draw clean bounding box + ground contact dot + pill label
                color = (40, 45, 255) if is_violator else ((0, 215, 115) if in_roi else (180, 180, 180))
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3 if is_violator else 2)
                cv2.circle(frame, (int(cx), int(by)), 4, (0, 255, 255), -1)

                plate_text = plate_map[tid]["text"] if tid in plate_map else ""
                speed_str = f"{speed:.0f} km/h" if valid or speed > 0 else "Measuring..."
                label = f"ID {tid} | {vclass.upper()} | {speed_str}"
                if is_violator:
                    label += " | OVERSPEED"
                draw_label_pill(
                    frame,
                    label,
                    int(x1),
                    int(y1) - 6,
                    bg_color=color if in_roi else (90, 95, 105),
                    text_color=(255, 255, 255),
                    font_scale=0.52,
                    thickness=2,
                )
                if plate_text:
                    draw_label_pill(
                        frame,
                        f"PLATE: {plate_text}",
                        int(x1),
                        int(y2) + 24,
                        bg_color=(20, 26, 40),
                        text_color=(0, 235, 255),
                        font_scale=0.48,
                        thickness=1,
                    )

                # Update peak speed for existing violators
                if is_violator and not newly_violated and tid in recorded_violations:
                    if max_speed > recorded_violations[tid]["max_speed"]:
                        recorded_violations[tid]["max_speed"] = max_speed
                        update_violation_max_speed(tid, max_speed, speed_limit, video_path.name)

                # Save newly confirmed violation
                if newly_violated:
                    ev_path = evidence_mgr.save_full_evidence(frame, tid, frame_number)
                    veh_crop_path = evidence_mgr.save_vehicle_crop(
                        original_frame, tr["box"], tid, frame_number
                    )
                    p_info = plate_map.get(tid)
                    p_num = p_info["text"] if p_info else "Unreadable"
                    p_conf = p_info["conf"] if p_info else 0.0
                    p_crop_path = (
                        evidence_mgr.save_plate_crop(p_info["plate_img"], tid, frame_number)
                        if p_info and p_info.get("plate_img") is not None
                        else ""
                    )

                    insert_violation(
                        track_id=tid,
                        vehicle_number=p_num,
                        speed=speed,
                        speed_limit=speed_limit,
                        frame_number=frame_number,
                        evidence_path=ev_path,
                        vehicle_class=vclass,
                        plate_confidence=p_conf,
                        max_speed=max_speed,
                        lane=lane,
                        video_timestamp=ts,
                        video_source=video_path.name,
                        vehicle_crop_path=veh_crop_path,
                        plate_crop_path=p_crop_path,
                    )
                    recorded_violations[tid] = {
                        "speed": speed,
                        "max_speed": max_speed,
                        "plate": p_num,
                        "class": vclass,
                    }
                    print(
                        f"  [VIOLATION] ID {tid} ({vclass}) | {speed:.1f} km/h "
                        f"(limit {speed_limit:.0f}) | {lane} | Plate: {p_num} | Frame {frame_number}"
                    )

            # HUD overlay
            frame = draw_hud(
                frame,
                frame_number=frame_number,
                total_frames=target_frames,
                fps=fps,
                speed_limit=speed_limit,
                active_vehicles=len(active_tracks),
                total_violations=len(recorded_violations),
                model_badge=model_badge,
                video_name=video_path.name,
                calibration_mode=speed_estimator.calibration_mode,
            )

            # Downscale >1920px longest side & guarantee even dims for fast H.264 export
            out_frame = frame
            fh, fw = frame.shape[:2]
            max_side = max(fw, fh)
            if max_side > 1920:
                scale = 1920.0 / max_side
                new_w = max(2, (int(round(fw * scale)) // 2) * 2)
                new_h = max(2, (int(round(fh * scale)) // 2) * 2)
                out_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            elif (fw % 2) or (fh % 2):
                out_frame = cv2.resize(frame, ((fw // 2) * 2, (fh // 2) * 2), interpolation=cv2.INTER_AREA)

            # Lazy init video writer
            if video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(
                    str(raw_output_path),
                    fourcc,
                    fps,
                    (out_frame.shape[1], out_frame.shape[0]),
                )
                if not video_writer.isOpened():
                    raise RuntimeError("Could not initialize OpenCV VideoWriter.")

            video_writer.write(out_frame)

            if frame_number % 100 == 0 or frame_number == target_frames:
                elapsed = max(1e-6, time.time() - start_time)
                proc_fps = frame_number / elapsed
                msg = (
                    f"Frame {frame_number}/{target_frames} ({proc_fps:.1f} FPS) | "
                    f"Tracked: {len(seen_track_ids)} | Violations: {len(recorded_violations)}"
                )
                print(msg)
                if progress_callback:
                    progress_callback(frame_number, target_frames, msg)

        completed_ok = True

    finally:
        if video_writer is not None:
            video_writer.release()
        if not completed_ok:
            if raw_output_path.exists():
                raw_output_path.unlink(missing_ok=True)
            if reset_db and backup_dir.exists():
                if (backup_dir / DATABASE_PATH.name).exists():
                    shutil.copy2(backup_dir / DATABASE_PATH.name, DATABASE_PATH)
                if (backup_dir / CSV_LOG_PATH.name).exists():
                    shutil.copy2(backup_dir / CSV_LOG_PATH.name, CSV_LOG_PATH)
                if (backup_dir / "evidence").exists():
                    _clear_old_evidence()
                    shutil.copytree(backup_dir / "evidence", EVIDENCE_DIR, dirs_exist_ok=True)
                shutil.rmtree(backup_dir, ignore_errors=True)
                print("[Video] Run interrupted — restored previous database, CSV, and evidence.")
        elif reset_db and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

    elapsed_total = max(1e-6, time.time() - start_time)
    processing_fps = frame_number / elapsed_total

    # Transcode to browser-playable H.264 MP4
    print("\n[Video] Transcoding output to browser-ready H.264 MP4...")
    if raw_output_path.exists():
        if transcode_to_h264(raw_output_path, per_video_output):
            raw_output_path.unlink(missing_ok=True)
            print(f"[Video] H.264 video ready: {per_video_output}")
        else:
            raw_output_path.replace(per_video_output)
            print(f"[Video] Saved mp4v output: {per_video_output}")

    # Mirror latest processed video to output/processed_video.mp4 for VS Code & dashboard
    if per_video_output.exists() and per_video_output.resolve() != mirror_output.resolve():
        shutil.copy2(per_video_output, mirror_output)
        print(f"[Video] Synced latest video to: {mirror_output}")

    # Export clean CSV synchronized with SQLite
    export_violations_csv(CSV_LOG_PATH)

    # Compute summary stats
    track_stats = speed_estimator.get_track_summary()
    all_avg_speeds = [s["avg_speed_kmh"] for s in track_stats.values() if s["avg_speed_kmh"] > 0]
    all_max_speeds = [s["max_speed_kmh"] for s in track_stats.values() if s["max_speed_kmh"] > 0]
    plates_recognized = sum(
        1 for v in recorded_violations.values() if v.get("plate", "Unreadable") != "Unreadable"
    )

    summary = {
        "video_source": video_path.name,
        "model_used": model_name,
        "is_custom_model": is_custom,
        "calibration_mode": speed_estimator.calibration_mode,
        "speed_limit": speed_limit,
        "total_frames": frame_number,
        "fps": fps,
        "processing_fps": round(processing_fps, 2),
        "total_vehicles": len(seen_track_ids),
        "total_violations": len(recorded_violations),
        "plates_recognized": plates_recognized,
        "avg_speed_kmh": round(float(np.mean(all_avg_speeds)), 1) if all_avg_speeds else 0.0,
        "peak_speed_kmh": round(float(max(all_max_speeds)), 1) if all_max_speeds else 0.0,
        "processed_video_path": str(per_video_output),
    }
    insert_run_summary(summary)

    print("\n========================================================")
    print("  PIPELINE COMPLETE")
    print("========================================================")
    print(f"Frames processed  : {summary['total_frames']} in {elapsed_total:.1f}s ({processing_fps:.1f} FPS)")
    print(f"Vehicles tracked  : {summary['total_vehicles']}")
    print(f"Violations logged : {summary['total_violations']}")
    print(f"Plates recognized : {summary['plates_recognized']}")
    print(f"Average speed     : {summary['avg_speed_kmh']} km/h")
    print(f"Peak speed        : {summary['peak_speed_kmh']} km/h")
    print(f"Per-video output  : {per_video_output}")
    print(f"Latest mirror     : {mirror_output}")
    print(f"Database          : output/traffic_violations.db")
    print(f"CSV log           : {CSV_LOG_PATH}")
    print("========================================================\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Based Vehicle Overspeeding Detection & ANPR Pipeline"
    )
    parser.add_argument("--video", type=str, default=str(DEFAULT_VIDEO), help="Input traffic video path")
    parser.add_argument("--speed-limit", type=float, default=None, help="Speed limit in km/h (auto-loaded from calibration JSON if omitted)")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD, help="Detection confidence threshold")
    parser.add_argument("--model", type=str, default=None, help="Optional custom model weights path")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on frames to process")
    parser.add_argument("--no-anpr", action="store_true", help="Disable ANPR license plate recognition")
    parser.add_argument("--keep-db", action="store_true", help="Append to existing SQLite database instead of resetting")
    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        speed_limit=args.speed_limit,
        conf_threshold=args.conf,
        model_path=args.model,
        max_frames=args.max_frames,
        enable_anpr=not args.no_anpr,
        reset_db=not args.keep_db,
    )


if __name__ == "__main__":
    main()
