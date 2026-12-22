"""
SQLite Database Layer for Overspeeding Violations and Run Summary Statistics.
"""

from contextlib import contextmanager
import csv
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from config import CSV_LOG_PATH, DATABASE_PATH, ensure_directories

CSV_COLUMNS = [
    "id",
    "track_id",
    "vehicle_class",
    "vehicle_number",
    "plate_confidence",
    "estimated_speed",
    "max_speed",
    "speed_limit",
    "excess_speed",
    "lane",
    "frame_number",
    "video_timestamp",
    "video_source",
    "recorded_at",
    "evidence_path",
    "vehicle_crop_path",
    "plate_crop_path",
]


@contextmanager
def _connect(db_path: Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    ensure_directories()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create_database(reset: bool = False, db_path: Path = DATABASE_PATH) -> None:
    """Create database tables with the full schema (optionally clearing old rows)."""
    with _connect(db_path) as conn:
        cur = conn.cursor()
        if reset:
            cur.execute("DROP TABLE IF EXISTS violations")
            cur.execute("DROP TABLE IF EXISTS run_summary")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id INTEGER NOT NULL,
                vehicle_class TEXT DEFAULT 'car',
                vehicle_number TEXT DEFAULT 'Unreadable',
                plate_confidence REAL DEFAULT 0.0,
                estimated_speed REAL NOT NULL,
                max_speed REAL NOT NULL,
                speed_limit REAL NOT NULL,
                excess_speed REAL NOT NULL,
                lane TEXT DEFAULT 'Lane 1',
                frame_number INTEGER NOT NULL,
                video_timestamp TEXT DEFAULT '00:00.0',
                video_source TEXT DEFAULT '',
                recorded_at TEXT DEFAULT CURRENT_TIMESTAMP,
                evidence_path TEXT DEFAULT '',
                vehicle_crop_path TEXT DEFAULT '',
                plate_crop_path TEXT DEFAULT ''
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS run_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_source TEXT,
                model_used TEXT,
                is_custom_model INTEGER DEFAULT 0,
                calibration_mode TEXT,
                speed_limit REAL,
                total_frames INTEGER,
                fps REAL,
                processing_fps REAL,
                total_vehicles INTEGER,
                total_violations INTEGER,
                plates_recognized INTEGER,
                avg_speed_kmh REAL,
                peak_speed_kmh REAL,
                processed_video_path TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def insert_violation(
    track_id: int,
    vehicle_number: str,
    speed: float,
    speed_limit: float,
    frame_number: int,
    evidence_path: str,
    vehicle_class: str = "car",
    plate_confidence: float = 0.0,
    max_speed: float | None = None,
    lane: str = "Lane 1",
    video_timestamp: str = "00:00.0",
    video_source: str = "",
    vehicle_crop_path: str = "",
    plate_crop_path: str = "",
    db_path: Path = DATABASE_PATH,
) -> int:
    """Insert a new overspeeding violation record and return its row ID."""
    peak = float(max_speed if max_speed is not None else speed)
    excess = round(max(0.0, float(speed) - float(speed_limit)), 1)
    with _connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO violations (
                track_id, vehicle_class, vehicle_number, plate_confidence,
                estimated_speed, max_speed, speed_limit, excess_speed,
                lane, frame_number, video_timestamp, video_source,
                evidence_path, vehicle_crop_path, plate_crop_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            int(track_id),
            vehicle_class,
            vehicle_number,
            round(float(plate_confidence), 3),
            round(float(speed), 1),
            round(peak, 1),
            round(float(speed_limit), 1),
            excess,
            lane,
            int(frame_number),
            video_timestamp,
            video_source,
            evidence_path,
            vehicle_crop_path,
            plate_crop_path,
        ))
        conn.commit()
        return int(cur.lastrowid)


def update_violation_plate(
    track_id: int,
    vehicle_number: str,
    plate_confidence: float,
    plate_crop_path: str = "",
    vehicle_crop_path: str = "",
    evidence_path: str = "",
    video_source: str = "",
    db_path: Path = DATABASE_PATH,
) -> None:
    """Update an existing violation row when a clearer plate read arrives later."""
    with _connect(db_path) as conn:
        cur = conn.cursor()
        query = """
            UPDATE violations
            SET vehicle_number = ?,
                plate_confidence = ?,
                plate_crop_path = CASE WHEN ? != '' THEN ? ELSE plate_crop_path END,
                vehicle_crop_path = CASE WHEN ? != '' THEN ? ELSE vehicle_crop_path END,
                evidence_path = CASE WHEN ? != '' THEN ? ELSE evidence_path END
            WHERE track_id = ?
        """
        params: list[Any] = [
            vehicle_number,
            round(float(plate_confidence), 3),
            plate_crop_path, plate_crop_path,
            vehicle_crop_path, vehicle_crop_path,
            evidence_path, evidence_path,
            int(track_id),
        ]
        if video_source:
            query += " AND video_source = ?"
            params.append(video_source)
        cur.execute(query, params)
        conn.commit()


def update_violation_max_speed(
    track_id: int,
    max_speed: float,
    speed_limit: float,
    video_source: str = "",
    db_path: Path = DATABASE_PATH,
) -> None:
    """Update peak speed and excess speed for an already recorded violator."""
    excess = round(max(0.0, float(max_speed) - float(speed_limit)), 1)
    with _connect(db_path) as conn:
        cur = conn.cursor()
        query = """
            UPDATE violations
            SET max_speed = MAX(max_speed, ?),
                excess_speed = MAX(excess_speed, ?)
            WHERE track_id = ?
        """
        params: list[Any] = [round(float(max_speed), 1), excess, int(track_id)]
        if video_source:
            query += " AND video_source = ?"
            params.append(video_source)
        cur.execute(query, params)
        conn.commit()


def insert_run_summary(summary: dict[str, Any], db_path: Path = DATABASE_PATH) -> None:
    with _connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO run_summary (
                video_source, model_used, is_custom_model, calibration_mode,
                speed_limit, total_frames, fps, processing_fps,
                total_vehicles, total_violations, plates_recognized,
                avg_speed_kmh, peak_speed_kmh, processed_video_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            summary.get("video_source", ""),
            summary.get("model_used", ""),
            int(bool(summary.get("is_custom_model", False))),
            summary.get("calibration_mode", "homography"),
            round(float(summary.get("speed_limit", 0.0)), 1),
            int(summary.get("total_frames", 0)),
            round(float(summary.get("fps", 0.0)), 2),
            round(float(summary.get("processing_fps", 0.0)), 2),
            int(summary.get("total_vehicles", 0)),
            int(summary.get("total_violations", 0)),
            int(summary.get("plates_recognized", 0)),
            round(float(summary.get("avg_speed_kmh", 0.0)), 1),
            round(float(summary.get("peak_speed_kmh", 0.0)), 1),
            summary.get("processed_video_path", ""),
        ))
        conn.commit()


def get_violations(db_path: Path = DATABASE_PATH) -> list[dict[str, Any]]:
    """Return all violations as a list of dictionaries ordered newest first."""
    if not db_path.exists():
        return []
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM violations ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]


def get_latest_run_summary(db_path: Path = DATABASE_PATH) -> dict[str, Any] | None:
    if not db_path.exists():
        return None
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM run_summary ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None


def export_violations_csv(
    csv_path: Path = CSV_LOG_PATH,
    db_path: Path = DATABASE_PATH,
) -> Path:
    """Write a clean, strictly formatted CSV synchronized with SQLite."""
    ensure_directories()
    rows = get_violations(db_path)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in reversed(rows):
            writer.writerow(row)
    return csv_path
