"""
AI Interview Proctoring System — Streamlit Entry Point
app.py

Manages webcam lifecycle, per-frame pipeline dispatch,
live dashboard rendering, and session report generation.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import time
import threading
import queue
import logging
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

from services.pipeline import ProcessingPipeline, PipelineResult
from services.logger import SessionLogger
from utils.helpers import (
    resize_frame, format_duration,
    classify_risk, generate_html_report,
)

# ── Logging Config ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Streamlit Page Config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Interview Proctor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0e1117; }
  .metric-card {
    background: #1a1d27;
    border: 1px solid #2d3041;
    border-radius: 10px;
    padding: 16px;
    text-align: center;
    margin-bottom: 8px;
  }
  .metric-card h2 { font-size: 2.2em; margin: 0; }
  .metric-card p  { color: #8b8fa8; font-size: .85em; margin: 0; }
  .alert-box {
    background: #2d1a1a;
    border-left: 4px solid #e74c3c;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 4px 0;
    font-size: .88em;
  }
  .status-ok   { color: #2ecc71; font-weight: bold; }
  .status-warn { color: #e74c3c; font-weight: bold; }
  .header-bar {
    background: linear-gradient(135deg, #1a1d27 0%, #2d3041 100%);
    border-radius: 10px;
    padding: 20px 28px;
    margin-bottom: 20px;
    border: 1px solid #3d4060;
  }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialisation ───────────────────────────────────────────────
def _init_state():
    defaults = {
        "monitoring":      False,
        "pipeline":        None,
        "session_logger":  None,
        "session_start":   None,
        "total_violations": 0,
        "face_alerts":     0,
        "pose_alerts":     0,
        "object_alerts":   0,
        "light_alerts":    0,
        "last_events":     [],   # rolling last-5 events for sidebar
        "frame_count":     0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Controls")
        st.divider()

        # Start / Stop
        if not st.session_state.monitoring:
            if st.button("▶ Start Monitoring", use_container_width=True, type="primary"):
                _start_session()
                st.rerun()
        else:
            elapsed = time.time() - (st.session_state.session_start or time.time())
            st.markdown(f"**🕐 Session:** `{format_duration(elapsed)}`")
            if st.button("⏹ Stop Monitoring", use_container_width=True, type="secondary"):
                _stop_session()
                st.rerun()

        st.divider()
        st.markdown("### 📊 Live Stats")

        risk_label, risk_color = classify_risk(st.session_state.total_violations)
        st.markdown(
            f"**Risk Level:** <span style='color:{risk_color};font-weight:bold'>{risk_label}</span>",
            unsafe_allow_html=True
        )
        st.metric("Total Violations",  st.session_state.total_violations)
        st.metric("Face Alerts",       st.session_state.face_alerts)
        st.metric("Head Pose Alerts",  st.session_state.pose_alerts)
        st.metric("Object Alerts",     st.session_state.object_alerts)
        st.metric("Lighting Alerts",   st.session_state.light_alerts)
        st.metric("Frames Processed",  st.session_state.frame_count)

        st.divider()
        st.markdown("### 🚨 Recent Events")
        if st.session_state.last_events:
            for evt in reversed(st.session_state.last_events[-5:]):
                st.markdown(
                    f"<div class='alert-box'>⚠ {evt}</div>",
                    unsafe_allow_html=True
                )
        else:
            st.markdown("<span style='color:#555'>No events yet.</span>", unsafe_allow_html=True)

        st.divider()
        st.markdown("### 📥 Export")
        _render_export_buttons()

        st.divider()
        st.caption("AI Interview Proctoring System v1.0")
        st.caption("Powered by MediaPipe · YOLOv8 · OpenCV")


def _render_export_buttons():
    slogger: SessionLogger = st.session_state.session_logger
    if slogger is None:
        st.info("Start a session to enable exports.")
        return

    # CSV download
    csv_bytes = slogger.get_csv_bytes()
    if csv_bytes:
        st.download_button(
            label="⬇ Download CSV Log",
            data=csv_bytes,
            file_name=f"session_{slogger.session_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # HTML Report download
    summary = slogger.get_summary()
    df      = slogger.get_dataframe()
    html_report = generate_html_report(summary, df)
    st.download_button(
        label="⬇ Download HTML Report",
        data=html_report.encode("utf-8"),
        file_name=f"report_{slogger.session_id}.html",
        mime="text/html",
        use_container_width=True,
    )


# ── Session Lifecycle ──────────────────────────────────────────────────────────
def _start_session():
    st.session_state.pipeline       = ProcessingPipeline()
    st.session_state.session_logger = SessionLogger()
    st.session_state.session_start  = time.time()
    st.session_state.monitoring     = True
    st.session_state.total_violations = 0
    st.session_state.face_alerts    = 0
    st.session_state.pose_alerts    = 0
    st.session_state.object_alerts  = 0
    st.session_state.light_alerts   = 0
    st.session_state.last_events    = []
    st.session_state.frame_count    = 0
    logger.info("Monitoring session started.")


def _stop_session():
    if st.session_state.pipeline:
        st.session_state.pipeline.release()
    st.session_state.monitoring = False
    logger.info("Monitoring session stopped.")


# ── Main Dashboard ─────────────────────────────────────────────────────────────
def render_dashboard():
    # Header
    st.markdown("""
    <div class='header-bar'>
      <h1 style='margin:0;color:#fff'>🎓 AI Interview Proctoring System</h1>
      <p style='margin:4px 0 0;color:#8b8fa8'>Real-time behavioural monitoring powered by Computer Vision</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.monitoring:
        _render_idle_screen()
        return

    # Active monitoring layout
    col_video, col_info = st.columns([3, 1], gap="medium")

    with col_video:
        st.markdown("#### 📹 Live Feed")
        video_placeholder = st.empty()

    with col_info:
        st.markdown("#### 📈 Status")
        status_placeholder  = st.empty()
        events_placeholder  = st.empty()

    # ── Webcam + Processing Loop ───────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Cannot access webcam. Ensure a camera is connected and permissions are granted.")
        _stop_session()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)

    pipeline: ProcessingPipeline = st.session_state.pipeline
    slogger:  SessionLogger       = st.session_state.session_logger

    try:
        while st.session_state.monitoring:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Frame capture failed. Retrying…")
                time.sleep(0.1)
                continue

            frame = resize_frame(frame, max_width=700)
            result: PipelineResult = pipeline.process(frame)
            st.session_state.frame_count += 1

            # ── Update counters & log events ──────────────────────────────
            if result.is_suspicious:
                for event_str in result.suspicious_events:
                    event_type = _classify_event_type(event_str)
                    _increment_counter(event_type)

                    slogger.log_event(
                        event_type=event_type,
                        description=event_str,
                        face_count=result.face_count,
                        head_direction=result.head_direction,
                        lighting=result.lighting_level,
                        frame=result.frame,
                    )

                    st.session_state.total_violations += 1
                    ts = datetime.fromtimestamp(result.timestamp).strftime("%H:%M:%S")
                    entry = f"[{ts}] {event_str}"
                    st.session_state.last_events.append(entry)
                    if len(st.session_state.last_events) > 50:
                        st.session_state.last_events.pop(0)

            # ── Render video frame ────────────────────────────────────────
            video_placeholder.image(
                result.frame,
                channels="BGR",
                use_container_width=True,
                caption=f"Frame #{st.session_state.frame_count}",
            )

            # ── Render status panel ───────────────────────────────────────
            elapsed = time.time() - st.session_state.session_start
            face_status  = "✅ OK" if result.face_count == 1 else f"⚠ {result.face_count} faces"
            pose_status  = ("✅ Forward" if result.head_direction == "Forward"
                            else f"⚠ {result.head_direction}")
            light_status = ("✅ OK" if "Optimal" in result.lighting_level
                            else f"⚠ {result.lighting_level}")

            risk_label, risk_color = classify_risk(st.session_state.total_violations)

            status_placeholder.markdown(f"""
| Metric | Value |
|--------|-------|
| ⏱ Duration | `{format_duration(elapsed)}` |
| 👤 Face | `{face_status}` |
| 🧭 Gaze | `{pose_status}` |
| 💡 Light | `{light_status}` |
| 🚨 Risk | `{risk_label}` |
| 📊 Violations | `{st.session_state.total_violations}` |
""")

            # Recent events in info panel
            recent = st.session_state.last_events[-5:]
            if recent:
                events_md = "**🚨 Recent Violations**\n\n"
                for e in reversed(recent):
                    events_md += f"> {e}\n\n"
                events_placeholder.markdown(events_md)

    finally:
        cap.release()


def _render_idle_screen():
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;'>
      <div style='font-size:5em;'>🎓</div>
      <h2 style='color:#fff;margin-top:10px;'>Ready to Monitor</h2>
      <p style='color:#8b8fa8;font-size:1.1em;max-width:500px;margin:10px auto;'>
        Click <strong>▶ Start Monitoring</strong> in the sidebar to begin
        real-time proctoring. Ensure your webcam is connected and permissions
        are granted.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("👁", "Face Detection",     "Detects absent or multiple faces in real-time"),
        ("🧭", "Head Pose",          "Tracks gaze direction (left, right, down)"),
        ("📱", "Object Detection",   "Identifies phones & prohibited objects via YOLOv8"),
        ("💡", "Lighting Check",     "Flags poor or uneven lighting conditions"),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
              <div style='font-size:2em'>{icon}</div>
              <strong style='color:#fff'>{title}</strong>
              <p>{desc}</p>
            </div>""", unsafe_allow_html=True)

    # Session history
    _render_session_history()


def _render_session_history():
    log_dir = Path("logs")
    csvs = sorted(log_dir.glob("session_*.csv"), reverse=True)[:5]
    if not csvs:
        return

    st.markdown("---")
    st.markdown("### 📂 Previous Sessions")
    for csv_path in csvs:
        try:
            df = pd.read_csv(csv_path)
            sid = csv_path.stem.replace("session_", "")
            events = len(df)
            risk, color = classify_risk(events)
            st.markdown(
                f"- **{sid}** — {events} events — "
                f"<span style='color:{color}'>{risk}</span>",
                unsafe_allow_html=True
            )
        except Exception:
            pass


def _classify_event_type(description: str) -> str:
    desc_lower = description.lower()
    if "face" in desc_lower or "multiple" in desc_lower:
        return "Face Detection"
    if "head" in desc_lower or "turned" in desc_lower or "gaze" in desc_lower or "looking" in desc_lower:
        return "Head Pose"
    if "phone" in desc_lower or "object" in desc_lower or "prohibited" in desc_lower:
        return "Object Detection"
    if "light" in desc_lower or "dark" in desc_lower or "bright" in desc_lower:
        return "Lighting"
    return "Unknown"


def _increment_counter(event_type: str):
    mapping = {
        "Face Detection": "face_alerts",
        "Head Pose":      "pose_alerts",
        "Object Detection": "object_alerts",
        "Lighting":       "light_alerts",
    }
    key = mapping.get(event_type)
    if key:
        st.session_state[key] += 1


# ── Entry Point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    render_sidebar()
    render_dashboard()
else:
    render_sidebar()
    render_dashboard()
