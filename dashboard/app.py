"""
Streamlit Dashboard for the AI-Based Vehicle Overspeeding Detection & ANPR System.

Launch:
    streamlit run dashboard/app.py
"""

from pathlib import Path
import json
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    BASE_DIR,
    CALIBRATION_DIR,
    CSV_LOG_PATH,
    CUSTOM_VEHICLE_MODEL,
    DEFAULT_OUTPUT_VIDEO,
    DEFAULT_VIDEO,
    EVAL_DIR,
    MODEL_COMPARISON_JSON,
    PLATE_MODEL_PATH,
    PROCESSED_VIDEOS_DIR,
    VEHICLE_DATASET_DIR,
    VIDEOS_DIR,
    get_active_vehicle_model,
    get_default_speed_limit_for_video,
    get_output_video_path,
)
from src.database import get_latest_run_summary, get_violations

# ---------------------------------------------------------------------------
# Page Config & Custom Dark Surveillance Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Overspeeding Detection & ANPR",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #0b0f17 0%, #0f1522 100%);
        color: #e6edf3;
    }
    .hero-card {
        background: linear-gradient(135deg, #131c2e 0%, #1a2844 60%, #102438 100%);
        border: 1px solid #2b4470;
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #a9bedc;
        margin: 0;
    }
    .kpi-card {
        background: #141c2c;
        border: 1px solid #25344f;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #8ba3c7;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 750;
        color: #f0f6fc;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #58a6ff;
        margin-top: 0.2rem;
    }
    .badge-custom {
        display: inline-block;
        background: #133926;
        border: 1px solid #2ea043;
        color: #56d364;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-warn {
        display: inline-block;
        background: #3d2415;
        border: 1px solid #d29922;
        color: #e3b341;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .ev-meta {
        font-size: 0.88rem;
        color: #c9d6ea;
        line-height: 1.65;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar Controls & System Status
# ---------------------------------------------------------------------------
active_model_path, is_custom_active = get_active_vehicle_model()
run_summary = get_latest_run_summary()
violations = get_violations()
df = pd.DataFrame(violations) if violations else pd.DataFrame()

with st.sidebar:
    st.markdown("## 🚦 Control Panel")
    st.markdown(
        f"**Vehicle Model:**<br>"
        f"{'<span class=\"badge-custom\">● Custom Fine-Tuned YOLO11n</span>' if is_custom_active else '<span class=\"badge-warn\">● Baseline yolo11n.pt</span>'}",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"**ANPR Detector:**<br>"
        f"{'<span class=\"badge-custom\">● YOLO11n Plate + EasyOCR</span>' if PLATE_MODEL_PATH.exists() else '<span class=\"badge-warn\">● Missing weights</span>'}",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("### Filter Violations")
    plate_search = st.text_input("Search Plate / Track ID", placeholder="e.g. AB12 or 7")
    if not df.empty:
        classes_avail = sorted(df["vehicle_class"].dropna().unique().tolist())
        selected_classes = st.multiselect("Vehicle Class", classes_avail, default=classes_avail)
        lanes_avail = sorted(df["lane"].dropna().unique().tolist())
        selected_lanes = st.multiselect("Lane", lanes_avail, default=lanes_avail)
        min_speed_filter = st.slider(
            "Minimum Speed (km/h)",
            min_value=0,
            max_value=int(max(120, df["estimated_speed"].max() + 5)),
            value=0,
        )
    else:
        selected_classes, selected_lanes, min_speed_filter = [], [], 0

    st.divider()
    if CSV_LOG_PATH.exists():
        st.download_button(
            label="📥 Download Violations CSV",
            data=CSV_LOG_PATH.read_bytes(),
            file_name="overspeeding_violations.csv",
            mime="text/csv",
            width="stretch",
        )
    if st.button("🔄 Refresh Data", width="stretch"):
        st.rerun()

# Apply filters
filtered_df = df.copy()
if not filtered_df.empty:
    if selected_classes:
        filtered_df = filtered_df[filtered_df["vehicle_class"].isin(selected_classes)]
    if selected_lanes:
        filtered_df = filtered_df[filtered_df["lane"].isin(selected_lanes)]
    if min_speed_filter > 0:
        filtered_df = filtered_df[filtered_df["estimated_speed"] >= min_speed_filter]
    if plate_search.strip():
        q = plate_search.strip().lower()
        filtered_df = filtered_df[
            filtered_df["vehicle_number"].astype(str).str.lower().str.contains(q)
            | filtered_df["track_id"].astype(str).str.contains(q)
        ]

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
speed_limit_disp = (
    run_summary["speed_limit"]
    if run_summary
    else get_default_speed_limit_for_video(DEFAULT_VIDEO)
)
video_src_disp = run_summary["video_source"] if run_summary else DEFAULT_VIDEO.name
st.markdown(f"""
<div class="hero-card">
    <p class="hero-title">AI Vehicle Overspeeding Detection &amp; ANPR System</p>
    <p class="hero-subtitle">
        Custom Fine-Tuned YOLO11n Detection &bull; ByteTrack Multi-Object Tracking &bull;
        Perspective Homography Speed Estimation &bull; Automated License Plate Recognition (OCR) &bull;
        Active Source: <b>{video_src_disp}</b> &bull; Limit: <b>{speed_limit_disp:.0f} km/h</b>
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# KPI Row
# ---------------------------------------------------------------------------
total_tracked = run_summary["total_vehicles"] if run_summary else 0
total_viol = len(df)
viol_rate = (total_viol / total_tracked * 100.0) if total_tracked > 0 else 0.0
peak_spd = float(df["max_speed"].max()) if not df.empty else (float(run_summary["peak_speed_kmh"]) if run_summary else 0.0)
avg_viol_spd = float(df["estimated_speed"].mean()) if not df.empty else 0.0
plates_ok = int((df["vehicle_number"] != "Unreadable").sum()) if not df.empty else 0
plate_rate = (plates_ok / total_viol * 100.0) if total_viol > 0 else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Vehicles Tracked</div>
        <div class="kpi-value">{total_tracked}</div>
        <div class="kpi-sub">ByteTrack persistent IDs</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Overspeed Violations</div>
        <div class="kpi-value" style="color:#ff6b6b;">{total_viol}</div>
        <div class="kpi-sub">{viol_rate:.1f}% of tracked vehicles</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Peak Recorded Speed</div>
        <div class="kpi-value" style="color:#f7b955;">{peak_spd:.1f}</div>
        <div class="kpi-sub">km/h (limit {speed_limit_disp:.0f})</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Avg Violator Speed</div>
        <div class="kpi-value">{avg_viol_spd:.1f}</div>
        <div class="kpi-sub">km/h smoothed estimate</div></div>""", unsafe_allow_html=True)
with k5:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Plates Recognized</div>
        <div class="kpi-value" style="color:#56d364;">{plates_ok}/{total_viol}</div>
        <div class="kpi-sub">{plate_rate:.0f}% ANPR capture rate</div></div>""", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_video, tab_records, tab_analytics, tab_eval, tab_run = st.tabs([
    "🎬 Processed Video",
    "🚨 Violations & Evidence",
    "📊 Speed Analytics",
    "🧪 Model Training & Calibration",
    "⚙️ Run New Analysis",
])

# === TAB 1: VIDEO ===
with tab_video:
    # Auto-sync notice when config.DEFAULT_VIDEO differs from the latest completed run
    latest_src_name = run_summary["video_source"] if run_summary else ""
    cfg_video_name = DEFAULT_VIDEO.name
    expected_processed = get_output_video_path(DEFAULT_VIDEO)

    if latest_src_name and latest_src_name != cfg_video_name:
        if expected_processed.exists() and expected_processed.stat().st_size > 10_000:
            st.warning(
                f"`config.py` is currently set to **`{cfg_video_name}`**, while the database "
                f"summary is from **`{latest_src_name}`**. You can view `{expected_processed.name}` "
                f"below, or re-run `{cfg_video_name}` in **Run New Analysis** to sync violations too."
            )
        else:
            st.warning(
                f"`config.py` is set to **`{cfg_video_name}`**, which has not finished processing yet "
                f"(currently showing **`{latest_src_name}`**). Go to **Run New Analysis** and process "
                f"`{cfg_video_name}`, or run `python main.py` in the terminal."
            )

    col_v, col_info = st.columns([2.2, 1])
    with col_v:
        st.subheader("Annotated Surveillance Footage")
        # Build selector of all available processed videos
        video_options: dict[str, Path] = {}
        if expected_processed.exists() and expected_processed.stat().st_size > 10_000:
            video_options[f"{expected_processed.name} (Matches config.py)"] = expected_processed
        if DEFAULT_OUTPUT_VIDEO.exists() and DEFAULT_OUTPUT_VIDEO.stat().st_size > 10_000:
            label = f"processed_video.mp4 (Latest: {latest_src_name or 'unknown'})"
            video_options[label] = DEFAULT_OUTPUT_VIDEO
        if PROCESSED_VIDEOS_DIR.exists():
            for pv in sorted(PROCESSED_VIDEOS_DIR.glob("*.mp4")):
                if pv.stat().st_size > 10_000 and pv.resolve() not in {p.resolve() for p in video_options.values()}:
                    video_options[pv.name] = pv

        if video_options:
            chosen_lbl = st.selectbox("Switch Processed Video", list(video_options.keys()))
            active_vid = video_options[chosen_lbl]
            st.video(str(active_vid))
            st.caption(
                f"Output: `{active_vid.relative_to(BASE_DIR)}` "
                f"({active_vid.stat().st_size / (1024*1024):.1f} MB, H.264 browser stream)"
            )
        else:
            st.info("No processed video found yet. Run the pipeline from the **Run New Analysis** tab or `python main.py`.")
    with col_info:
        st.subheader("Latest Run Metadata")
        if run_summary:
            st.json({
                "config_default_video": cfg_video_name,
                "video_source": run_summary["video_source"],
                "model_used": run_summary["model_used"],
                "is_custom_model": bool(run_summary["is_custom_model"]),
                "calibration_mode": run_summary["calibration_mode"],
                "speed_limit_kmh": run_summary["speed_limit"],
                "frames_processed": run_summary["total_frames"],
                "source_fps": run_summary["fps"],
                "cpu_processing_fps": run_summary["processing_fps"],
                "avg_speed_kmh": run_summary["avg_speed_kmh"],
                "peak_speed_kmh": run_summary["peak_speed_kmh"],
            })
        else:
            st.caption("Run metadata will appear after processing a video (or wait for the active run to finish).")

# === TAB 2: VIOLATIONS & EVIDENCE ===
with tab_records:
    st.subheader(f"Overspeeding Violation Records ({len(filtered_df)})")
    if filtered_df.empty:
        st.info("No violation records match the current filters.")
    else:
        display_cols = [
            "id", "track_id", "vehicle_class", "vehicle_number", "plate_confidence",
            "estimated_speed", "max_speed", "speed_limit", "excess_speed",
            "lane", "video_timestamp", "frame_number",
        ]
        present_cols = [c for c in display_cols if c in filtered_df.columns]
        st.dataframe(
            filtered_df[present_cols].rename(columns={
                "id": "#",
                "track_id": "Track ID",
                "vehicle_class": "Class",
                "vehicle_number": "Plate Number",
                "plate_confidence": "OCR Conf",
                "estimated_speed": "Trigger Speed (km/h)",
                "max_speed": "Peak Speed (km/h)",
                "speed_limit": "Limit (km/h)",
                "excess_speed": "Excess (km/h)",
                "lane": "Lane",
                "video_timestamp": "Timestamp",
                "frame_number": "Frame",
            }),
            width="stretch",
            hide_index=True,
        )

        st.markdown("### Evidence Gallery")
        for _, row in filtered_df.head(20).iterrows():
            title = (
                f"Track ID {row['track_id']}  |  {str(row['vehicle_class']).upper()}  |  "
                f"{row['estimated_speed']:.1f} km/h (+{row['excess_speed']:.1f})  |  "
                f"Plate: {row['vehicle_number']}  |  {row['lane']} @ {row['video_timestamp']}"
            )
            with st.expander(title, expanded=False):
                c1, c2, c3 = st.columns([2.2, 1, 1])
                ev_p = BASE_DIR / str(row.get("evidence_path", ""))
                veh_p = BASE_DIR / str(row.get("vehicle_crop_path", ""))
                plt_p = BASE_DIR / str(row.get("plate_crop_path", ""))
                with c1:
                    if ev_p.is_file():
                        st.image(str(ev_p), caption="Annotated Full Evidence Frame", width="stretch")
                    else:
                        st.caption("Full frame image unavailable.")
                with c2:
                    if veh_p.is_file():
                        st.image(str(veh_p), caption="Cropped Vehicle", width="stretch")
                    else:
                        st.caption("No vehicle crop saved.")
                with c3:
                    if plt_p.is_file():
                        st.image(str(plt_p), caption=f"Detected Plate: {row['vehicle_number']}", width="stretch")
                    else:
                        st.info(f"Plate status: {row['vehicle_number']}")
                    st.markdown(f"""
                    <div class="ev-meta">
                        <b>Track ID:</b> {row['track_id']}<br>
                        <b>Class:</b> {str(row['vehicle_class']).title()}<br>
                        <b>Trigger Speed:</b> {row['estimated_speed']:.1f} km/h<br>
                        <b>Peak Speed:</b> {row['max_speed']:.1f} km/h<br>
                        <b>Excess:</b> +{row['excess_speed']:.1f} km/h<br>
                        <b>OCR Conf:</b> {row['plate_confidence']:.2f}<br>
                        <b>Frame:</b> {row['frame_number']} ({row['video_timestamp']})
                    </div>
                    """, unsafe_allow_html=True)

# === TAB 3: ANALYTICS ===
with tab_analytics:
    if filtered_df.empty:
        st.info("No data available for analytics yet.")
    else:
        a1, a2 = st.columns(2)
        with a1:
            fig_hist = px.histogram(
                filtered_df,
                x="estimated_speed",
                nbins=12,
                color="vehicle_class",
                title="Violation Speed Distribution (km/h)",
                template="plotly_dark",
                color_discrete_sequence=["#ff6b6b", "#f7b955", "#58a6ff", "#56d364"],
            )
            fig_hist.add_vline(
                x=speed_limit_disp,
                line_dash="dash",
                line_color="#00e5ff",
                annotation_text=f"Limit {speed_limit_disp:.0f} km/h",
            )
            st.plotly_chart(fig_hist, width="stretch")
        with a2:
            lane_counts = filtered_df.groupby("lane").size().reset_index(name="Violations")
            fig_lane = px.bar(
                lane_counts,
                x="lane",
                y="Violations",
                color="lane",
                title="Violations by Road Lane",
                template="plotly_dark",
                color_discrete_sequence=["#58a6ff", "#f7b955", "#ff6b6b"],
            )
            st.plotly_chart(fig_lane, width="stretch")

        b1, b2 = st.columns(2)
        with b1:
            cls_counts = filtered_df.groupby("vehicle_class").size().reset_index(name="Count")
            fig_pie = px.pie(
                cls_counts,
                names="vehicle_class",
                values="Count",
                hole=0.45,
                title="Offending Vehicle Class Breakdown",
                template="plotly_dark",
                color_discrete_sequence=["#ff6b6b", "#58a6ff", "#f7b955", "#56d364"],
            )
            st.plotly_chart(fig_pie, width="stretch")
        with b2:
            fig_scatter = px.scatter(
                filtered_df,
                x="frame_number",
                y="max_speed",
                color="vehicle_class",
                size="excess_speed",
                hover_data=["track_id", "vehicle_number", "lane", "video_timestamp"],
                title="Peak Speed Timeline Across Video",
                template="plotly_dark",
                color_discrete_sequence=["#ff6b6b", "#f7b955", "#58a6ff", "#56d364"],
            )
            fig_scatter.add_hline(y=speed_limit_disp, line_dash="dash", line_color="#00e5ff")
            st.plotly_chart(fig_scatter, width="stretch")

# === TAB 4: MODEL TRAINING & CALIBRATION ===
with tab_eval:
    st.subheader("Baseline Pretrained vs Custom Fine-Tuned YOLO11n")
    if MODEL_COMPARISON_JSON.exists():
        comp = json.loads(MODEL_COMPARISON_JSON.read_text(encoding="utf-8"))
        base = comp["baseline"]
        cust = comp["custom"]
        comp_df = pd.DataFrame([
            {
                "Model": base["type"],
                "Precision": base["precision"],
                "Recall": base["recall"],
                "F1 Score": base["f1_score"],
                "mAP@50": base["map50"],
                "VMS Sign FPs": base["sign_false_positives"],
                "Duplicate Boxes": base["duplicate_class_boxes"],
                "Latency (ms)": base["avg_latency_ms"],
                "CPU FPS": base["inference_fps"],
            },
            {
                "Model": cust["type"],
                "Precision": cust["precision"],
                "Recall": cust["recall"],
                "F1 Score": cust["f1_score"],
                "mAP@50": cust["map50"],
                "VMS Sign FPs": cust["sign_false_positives"],
                "Duplicate Boxes": cust["duplicate_class_boxes"],
                "Latency (ms)": cust["avg_latency_ms"],
                "CPU FPS": cust["inference_fps"],
            },
        ])
        st.dataframe(comp_df, width="stretch", hide_index=True)
        chart_p = EVAL_DIR / "model_comparison.png"
        if chart_p.exists():
            st.image(str(chart_p), caption="Held-Out Temporal Test Split Comparison", width="stretch")
        if cust.get("per_class"):
            st.markdown("#### Per-Class Breakdown (Custom Fine-Tuned Model — Held-Out Test Split)")
            pc_rows = [
                {
                    "Class": cname.title(),
                    "GT Boxes": st_c["gt"],
                    "TP": st_c["tp"],
                    "FP": st_c["fp"],
                    "FN": st_c["fn"],
                    "Precision": st_c["precision"],
                    "Recall": st_c["recall"],
                }
                for cname, st_c in cust["per_class"].items()
            ]
            st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)
        st.caption(comp.get("notes", ""))
    else:
        st.info("Run `python -m tests.evaluate_models` to generate the baseline vs custom benchmark.")

    st.markdown("### Training Curves & Validation Predictions")
    run_dir = EVAL_DIR / "training_run"
    tc1, tc2 = st.columns(2)
    with tc1:
        res_plot = run_dir / "results.png" if (run_dir / "results.png").exists() else run_dir / "results.svg"
        if res_plot.exists():
            st.image(str(res_plot), caption="YOLO11n Fine-Tuning Curves (Loss, P, R, mAP)", width="stretch")
    with tc2:
        cm_plot = (
            run_dir / "confusion_matrix_normalized.png"
            if (run_dir / "confusion_matrix_normalized.png").exists()
            else run_dir / "confusion_matrix_normalized.svg"
        )
        if cm_plot.exists():
            st.image(str(cm_plot), caption="Normalized Confusion Matrix", width="stretch")
    vp1, vp2 = st.columns(2)
    with vp1:
        if (run_dir / "val_batch0_labels.jpg").exists():
            st.image(str(run_dir / "val_batch0_labels.jpg"), caption="Validation Ground-Truth Labels (Batch 0)", width="stretch")
    with vp2:
        if (run_dir / "val_batch0_pred.jpg").exists():
            st.image(str(run_dir / "val_batch0_pred.jpg"), caption="Custom Fine-Tuned Predictions (Batch 0)", width="stretch")

    st.markdown("### Perspective Homography & Bird's-Eye View Calibration")
    cal_imgs = sorted(CALIBRATION_DIR.glob("*_homography_check.jpg"))
    if cal_imgs:
        for ci in cal_imgs:
            st.image(str(ci), caption=f"Homography Verification — {ci.stem.replace('_homography_check', '.mp4')}", width="stretch")

    with st.expander("🛠️ Interactive Camera Calibration Studio (Calibrate Any New Video)"):
        import cv2
        import numpy as np
        from src.calibrate_camera import build_bev_preview_array, save_calibration

        studio_videos = sorted(
            p for p in VIDEOS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        )
        if not studio_videos:
            st.info("No videos available in `datasets/videos/`.")
        else:
            sel_name = st.selectbox(
                "Select Video to Calibrate",
                [v.name for v in studio_videos],
                key="cal_studio_video",
            )
            sel_path = VIDEOS_DIR / sel_name
            cap_s = cv2.VideoCapture(str(sel_path))
            sw = int(cap_s.get(cv2.CAP_PROP_FRAME_WIDTH))
            sh = int(cap_s.get(cv2.CAP_PROP_FRAME_HEIGHT))
            sfps = float(cap_s.get(cv2.CAP_PROP_FPS)) or 25.0
            stot = max(1, int(cap_s.get(cv2.CAP_PROP_FRAME_COUNT)))
            frame_idx = st.slider("Reference Frame", 0, max(0, stot - 1), min(60, stot // 5), key="cal_frame_idx")
            cap_s.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok_s, frame_s = cap_s.read()
            cap_s.release()

            if ok_s:
                cal_file = CALIBRATION_DIR / f"{sel_path.stem}_calibration.json"
                if cal_file.exists():
                    existing_cal = json.loads(cal_file.read_text(encoding="utf-8"))
                    def_pts = existing_cal["image_points"]
                    def_w = float(existing_cal.get("total_width_m", 7.5))
                    def_l = float(existing_cal.get("zone_length_m", 50.0))
                    def_lanes = int(existing_cal.get("num_lanes", 2))
                    def_lim = float(existing_cal.get("speed_limit_kmh", 60.0))
                else:
                    def_pts = [
                        [int(sw * 0.30), int(sh * 0.55)],
                        [int(sw * 0.70), int(sh * 0.55)],
                        [int(sw * 0.85), int(sh * 0.88)],
                        [int(sw * 0.15), int(sh * 0.88)],
                    ]
                    def_w, def_l, def_lanes, def_lim = 7.5, 50.0, 2, 60.0

                pcols = st.columns(4)
                pts_ui = []
                names_pt = ["P1 Top-Left", "P2 Top-Right", "P3 Bot-Right", "P4 Bot-Left"]
                for i, pcol in enumerate(pcols):
                    with pcol:
                        px = st.number_input(f"{names_pt[i]} X", 0, sw - 1, int(min(max(0, def_pts[i][0]), sw - 1)), key=f"cal_x_{sel_name}_{i}")
                        py = st.number_input(f"{names_pt[i]} Y", 0, sh - 1, int(min(max(0, def_pts[i][1]), sh - 1)), key=f"cal_y_{sel_name}_{i}")
                        pts_ui.append([float(px), float(py)])

                mcols = st.columns(4)
                with mcols[0]:
                    cw = st.number_input("Zone Width (m)", 2.0, 40.0, float(def_w), 0.25, key=f"cal_w_{sel_name}")
                with mcols[1]:
                    cl = st.number_input("Zone Length (m)", 5.0, 200.0, float(def_l), 1.0, key=f"cal_l_{sel_name}")
                with mcols[2]:
                    clanes = st.number_input("Lanes in Quad", 1, 8, int(def_lanes), 1, key=f"cal_lanes_{sel_name}")
                with mcols[3]:
                    clim = st.number_input("Speed Limit (km/h)", 20.0, 180.0, float(def_lim), 5.0, key=f"cal_lim_{sel_name}")

                preview_bgr = build_bev_preview_array(
                    frame_s,
                    image_points=pts_ui,
                    roi_polygon=pts_ui,
                    zone_length_m=cl,
                    total_width_m=cw,
                )
                st.image(cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB), caption="Live Homography & Bird's-Eye View Preview", width="stretch")

                if st.button("💾 Save Calibration JSON", key=f"save_cal_{sel_name}"):
                    new_cal = {
                        "video_name": sel_name,
                        "description": f"User-calibrated {sw}x{sh} road plane ({cw:.2f}m x {cl:.1f}m).",
                        "fps": round(sfps, 3),
                        "frame_width": sw,
                        "frame_height": sh,
                        "reference_standard": "Interactive Calibration Studio",
                        "num_lanes": int(clanes),
                        "lane_width_m": round(cw / max(1, clanes), 3),
                        "total_width_m": float(cw),
                        "zone_length_m": float(cl),
                        "speed_limit_kmh": float(clim),
                        "direction": "approaching",
                        "image_points": pts_ui,
                        "world_points_m": [[0.0, 0.0], [float(cw), 0.0], [float(cw), float(cl)], [0.0, float(cl)]],
                        "roi_polygon": [[int(x), int(y)] for x, y in pts_ui],
                    }
                    save_calibration(new_cal, cal_file)
                    cv2.imwrite(str(CALIBRATION_DIR / f"{sel_path.stem}_homography_check.jpg"), preview_bgr)
                    st.success(f"Saved calibration to `{cal_file.relative_to(BASE_DIR)}`! Now run this video in Tab 5.")

    sample_lbls = VEHICLE_DATASET_DIR / "sample_labels.jpg"
    if sample_lbls.exists():
        with st.expander("View Curated Training Dataset Sample Labels"):
            st.image(str(sample_lbls), caption="Semi-Automated Teacher-Verified Training Annotations", width="stretch")

# === TAB 5: RUN NEW ANALYSIS ===
with tab_run:
    st.subheader("Process a Traffic Video Through the Pipeline")
    video_files = sorted(
        p for p in VIDEOS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    )
    video_names = [v.name for v in video_files]
    default_idx = video_names.index(DEFAULT_VIDEO.name) if DEFAULT_VIDEO.name in video_names else 0

    chosen_video = st.selectbox("Select Video", video_names, index=default_idx) if video_names else None
    auto_limit = int(round(get_default_speed_limit_for_video(VIDEOS_DIR / chosen_video))) if chosen_video else 90

    with st.form("run_pipeline_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            uploaded = st.file_uploader("Or Upload New MP4 Video", type=["mp4", "avi", "mov", "mkv"])
            st.caption(f"Active selection: **{chosen_video or 'None'}** (auto-limit: {auto_limit} km/h)")
        with c2:
            new_limit = st.number_input("Speed Limit (km/h)", min_value=20, max_value=180, value=auto_limit, step=5)
            new_conf = st.slider("Detection Confidence", 0.15, 0.85, 0.40, 0.05)
        with c3:
            new_max_frames = st.number_input("Max Frames (0 = Full Video)", min_value=0, max_value=10000, value=400, step=100)
            new_anpr = st.checkbox("Enable ANPR License Plate OCR", value=True)

        submitted = st.form_submit_button("🚀 Start Processing", type="primary")

    if submitted:
        from main import run_pipeline
        target_path: Path | None = None
        if uploaded is not None:
            target_path = VIDEOS_DIR / uploaded.name
            target_path.write_bytes(uploaded.getbuffer())
        elif chosen_video:
            target_path = VIDEOS_DIR / chosen_video

        if target_path is None:
            st.error("Please select or upload a video file.")
        else:
            prog_bar = st.progress(0, text="Initializing pipeline...")
            status_box = st.empty()

            def _cb(cur: int, tot: int, msg: str) -> None:
                prog_bar.progress(min(1.0, cur / max(1, tot)), text=msg)
                status_box.caption(msg)

            with st.spinner("Running custom YOLO11n + ByteTrack + Homography + ANPR..."):
                summary = run_pipeline(
                    video_path=target_path,
                    speed_limit=float(new_limit),
                    conf_threshold=float(new_conf),
                    max_frames=None if new_max_frames == 0 else int(new_max_frames),
                    enable_anpr=new_anpr,
                    reset_db=True,
                    progress_callback=_cb,
                )
            prog_bar.progress(1.0, text="Completed!")
            st.success(
                f"Done! Processed **{summary['video_source']}**: tracked **{summary['total_vehicles']}** vehicles, "
                f"logged **{summary['total_violations']}** violations, "
                f"recognized **{summary['plates_recognized']}** plates."
            )
            st.info("Saved to both `output/processed_videos/` and `output/processed_video.mp4`. Click **Refresh Data** in the sidebar!")

    st.divider()
    st.markdown("### Dataset & Model Auto-Sync Status")
    summary_json_p = VEHICLE_DATASET_DIR / "dataset_summary.json"
    trained_videos: set[str] = set()
    if summary_json_p.exists():
        try:
            trained_videos = set(json.loads(summary_json_p.read_text(encoding="utf-8")).keys())
        except Exception:
            trained_videos = set()
    current_videos = {p.name for p in video_files}
    new_untrained = sorted(current_videos - trained_videos)
    if new_untrained:
        st.warning(
            f"New video(s) detected in `datasets/videos/` not yet included in the custom training dataset: "
            f"**{', '.join(new_untrained)}**. Rebuild & retrain anytime with:\n"
            f"```powershell\npython -m src.prepare_dataset\npython -m src.train_vehicle_model\n```"
        )
    else:
        st.success(
            f"All videos in `datasets/videos/` ({', '.join(sorted(current_videos))}) "
            f"are included in the custom YOLO11n training dataset."
        )
