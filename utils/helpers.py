"""
Utility Helpers
Frame encoding, timestamp formatting, event type classification,
and report generation utilities.
"""

import cv2
import numpy as np
import base64
import time
from datetime import datetime
from typing import List
import pandas as pd


def frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 85) -> bytes:
    """Encode a BGR numpy frame to JPEG bytes for Streamlit display."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def frame_to_base64(frame: np.ndarray, quality: int = 80) -> str:
    """Encode frame to base64 string for HTML embedding."""
    jpg_bytes = frame_to_jpeg_bytes(frame, quality)
    return base64.b64encode(jpg_bytes).decode("utf-8")


def resize_frame(frame: np.ndarray, max_width: int = 800) -> np.ndarray:
    """Proportionally resize frame to max_width pixels wide."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def format_duration(seconds: float) -> str:
    """Format elapsed seconds to MM:SS string."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def classify_risk(event_count: int) -> tuple[str, str]:
    """Return (risk_label, css_color) based on event count."""
    if event_count == 0:   return "LOW",      "#2ecc71"
    if event_count <= 5:   return "MEDIUM",   "#f39c12"
    if event_count <= 15:  return "HIGH",     "#e67e22"
    return "CRITICAL", "#e74c3c"


def generate_html_report(summary: dict, events_df: pd.DataFrame) -> str:
    """
    Generate a self-contained HTML session report.
    Returns the HTML string for download.
    """
    risk, color = classify_risk(summary.get("total_events", 0))
    rows = ""
    if not events_df.empty:
        for _, row in events_df.iterrows():
            rows += f"""
            <tr>
              <td>{row.get('datetime','')}</td>
              <td><strong>{row.get('event_type','')}</strong></td>
              <td>{row.get('description','')}</td>
              <td>{row.get('head_direction','')}</td>
              <td>{row.get('lighting','')}</td>
            </tr>"""

    breakdown_rows = ""
    for etype, cnt in summary.get("event_breakdown", {}).items():
        breakdown_rows += f"<tr><td>{etype}</td><td>{cnt}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>Interview Proctoring Report – {summary.get('session_id','')}</title>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; background:#f5f6fa; color:#2c3e50; margin:0; padding:20px; }}
    .container {{ max-width:960px; margin:auto; background:#fff; border-radius:10px;
                  padding:30px; box-shadow:0 4px 20px rgba(0,0,0,.1); }}
    h1 {{ color:#2c3e50; border-bottom:3px solid #3498db; padding-bottom:10px; }}
    .badge {{ display:inline-block; padding:6px 18px; border-radius:20px;
              font-weight:bold; font-size:1.1em; background:{color}; color:#fff; }}
    .stats {{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin:20px 0; }}
    .stat-card {{ background:#f8f9fa; border-radius:8px; padding:16px; text-align:center; }}
    .stat-card h3 {{ margin:0; font-size:2em; color:#3498db; }}
    .stat-card p {{ margin:4px 0 0; font-size:.85em; color:#7f8c8d; }}
    table {{ width:100%; border-collapse:collapse; margin-top:16px; }}
    th {{ background:#3498db; color:#fff; padding:10px; text-align:left; }}
    td {{ padding:8px 10px; border-bottom:1px solid #ecf0f1; }}
    tr:hover {{ background:#f0f4ff; }}
  </style>
</head>
<body>
<div class="container">
  <h1>🎓 AI Interview Proctoring Report</h1>
  <p><strong>Session ID:</strong> {summary.get('session_id','')} &nbsp;|&nbsp;
     <strong>Start:</strong> {summary.get('start_time','')} &nbsp;|&nbsp;
     <strong>Duration:</strong> {format_duration(summary.get('duration_sec', 0))}
  </p>
  <p>Risk Level: <span class="badge">{risk}</span></p>

  <div class="stats">
    <div class="stat-card"><h3>{summary.get('total_events',0)}</h3><p>Total Violations</p></div>
    <div class="stat-card"><h3>{len(summary.get('event_breakdown',{}))}</h3><p>Event Types</p></div>
    <div class="stat-card"><h3>{format_duration(summary.get('duration_sec',0))}</h3><p>Session Duration</p></div>
  </div>

  <h2>Event Breakdown</h2>
  <table>
    <tr><th>Event Type</th><th>Count</th></tr>
    {breakdown_rows if breakdown_rows else '<tr><td colspan="2">No events recorded</td></tr>'}
  </table>

  <h2>Detailed Event Log</h2>
  <table>
    <tr><th>Time</th><th>Type</th><th>Description</th><th>Head</th><th>Lighting</th></tr>
    {rows if rows else '<tr><td colspan="5">No suspicious events detected.</td></tr>'}
  </table>
</div>
</body></html>"""
    return html
