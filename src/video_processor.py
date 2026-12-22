"""
Video I/O, HUD rendering, and browser-compatible H.264 transcoding utilities.
"""

from pathlib import Path
import subprocess
import cv2
import numpy as np


def get_video_metadata(video_path: str | Path) -> dict[str, float | int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS ({fps}) in video: {video_path}")
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "duration_s": round(total_frames / fps, 2),
    }


def format_timestamp(frame_number: int, fps: float) -> str:
    seconds = frame_number / max(1e-6, fps)
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"


def draw_label_pill(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.55,
    thickness: int = 2,
) -> None:
    """Draw a crisp rounded-look pill label that stays readable over bright skies."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 6, 4
    h, w = frame.shape[:2]
    x1 = max(0, min(x, w - tw - 2 * pad_x))
    y2 = max(th + 2 * pad_y, min(y, h - 2))
    y1 = y2 - th - 2 * pad_y
    x2 = min(w, x1 + tw + 2 * pad_x)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + pad_x, y2 - pad_y - baseline // 2),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def transcode_to_h264(input_path: Path, output_path: Path) -> bool:
    """Transcode OpenCV mp4v output to browser-playable H.264 (yuv420p, even dims)."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False

    tmp_out = output_path.with_suffix(".h264.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(input_path),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 1000:
        tmp_out.replace(output_path)
        return True
    if tmp_out.exists():
        tmp_out.unlink(missing_ok=True)
    return False


def draw_hud(
    frame: np.ndarray,
    frame_number: int,
    total_frames: int,
    fps: float,
    speed_limit: float,
    active_vehicles: int,
    total_violations: int,
    model_badge: str,
    video_name: str = "",
    calibration_mode: str = "homography",
) -> np.ndarray:
    """Draw a crisp surveillance HUD banner that scales cleanly for landscape & portrait."""
    h, w = frame.shape[:2]
    is_portrait = h > w
    scale = max(0.75, min(2.0, w / (1080.0 if is_portrait else 1920.0)))
    overlay = frame.copy()
    panel_w = min(w - 24, int(580 * scale))
    lines = 4 if video_name else 3
    panel_h = int((26 * lines + 18) * scale)
    pad_x = int(14 * scale)
    pad_y = int(14 * scale)
    cv2.rectangle(overlay, (pad_x, pad_y), (pad_x + panel_w, pad_y + panel_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)
    border_col = (70, 180, 255) if calibration_mode == "homography" else (0, 190, 255)
    cv2.rectangle(frame, (pad_x, pad_y), (pad_x + panel_w, pad_y + panel_h), border_col, max(1, int(scale)))

    ts = format_timestamp(frame_number, fps)
    cal_tag = "HOMOGRAPHY" if calibration_mode == "homography" else "UNCALIBRATED"
    line1 = f"AI OVERSPEEDING & ANPR | {model_badge}"
    line2 = f"Limit: {speed_limit:.0f} km/h | Active: {active_vehicles} | Violations: {total_violations}"
    line3 = f"Frame: {frame_number}/{total_frames} | Time: {ts} | {cal_tag}"

    tx = pad_x + int(12 * scale)
    y0 = pad_y + int(25 * scale)
    step = int(24 * scale)
    cv2.putText(frame, line1, (tx, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.50 * scale, (100, 220, 255), max(1, int(1.6 * scale)), cv2.LINE_AA)
    cv2.putText(frame, line2, (tx, y0 + step), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (235, 240, 248), max(1, int(scale)), cv2.LINE_AA)
    cv2.putText(frame, line3, (tx, y0 + 2 * step), cv2.FONT_HERSHEY_SIMPLEX, 0.44 * scale, (185, 198, 218), max(1, int(scale)), cv2.LINE_AA)
    if video_name:
        src_col = (130, 238, 175) if calibration_mode == "homography" else (0, 205, 255)
        cv2.putText(frame, f"Source: {video_name}", (tx, y0 + 3 * step), cv2.FONT_HERSHEY_SIMPLEX, 0.43 * scale, src_col, max(1, int(scale)), cv2.LINE_AA)
    return frame
