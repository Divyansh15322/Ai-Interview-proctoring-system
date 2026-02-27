"""
Session Logger Service
Persists suspicious events to CSV, captures violation screenshots,
and generates a structured session summary report.
"""

import os
import csv
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

LOGS_DIR       = Path("logs")
SCREENSHOTS_DIR = LOGS_DIR / "screenshots"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_FIELDS = [
    "timestamp", "datetime", "event_type", "description",
    "face_count", "head_direction", "lighting", "screenshot_path"
]


@dataclass
class SessionEvent:
    timestamp: float
    event_type: str
    description: str
    face_count: int
    head_direction: str
    lighting: str
    screenshot_path: str = ""

    @property
    def datetime_str(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M:%S")


class SessionLogger:
    """
    Manages a single interview session's event log.
    Thread-safe CSV writes; screenshot saves on violation.
    """

    # Cooldown between same-type events (seconds) to avoid log spam
    EVENT_COOLDOWN = 3.0

    def __init__(self, session_id: Optional[str] = None):
        self.session_id   = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path     = LOGS_DIR / f"session_{self.session_id}.csv"
        self.events: List[SessionEvent] = []
        self.start_time   = time.time()
        self._last_event_times: dict = {}

        self._init_csv()

    def _init_csv(self):
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()

    def log_event(
        self,
        event_type: str,
        description: str,
        face_count: int,
        head_direction: str,
        lighting: str,
        frame: Optional[np.ndarray] = None,
    ) -> Optional[SessionEvent]:
        """
        Log a suspicious event with optional screenshot.
        Respects per-event-type cooldown to prevent flooding.
        """
        now = time.time()
        last = self._last_event_times.get(event_type, 0)
        if now - last < self.EVENT_COOLDOWN:
            return None

        self._last_event_times[event_type] = now

        screenshot_path = ""
        if frame is not None:
            screenshot_path = self._save_screenshot(frame, event_type)

        event = SessionEvent(
            timestamp=now,
            event_type=event_type,
            description=description,
            face_count=face_count,
            head_direction=head_direction,
            lighting=lighting,
            screenshot_path=screenshot_path,
        )
        self.events.append(event)
        self._write_event_to_csv(event)
        return event

    def _save_screenshot(self, frame: np.ndarray, event_type: str) -> str:
        safe_type = event_type.replace(" ", "_").replace("/", "-")
        filename  = f"{self.session_id}_{safe_type}_{int(time.time())}.jpg"
        filepath  = SCREENSHOTS_DIR / filename
        cv2.imwrite(str(filepath), frame)
        return str(filepath)

    def _write_event_to_csv(self, event: SessionEvent):
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow({
                "timestamp":       event.timestamp,
                "datetime":        event.datetime_str,
                "event_type":      event.event_type,
                "description":     event.description,
                "face_count":      event.face_count,
                "head_direction":  event.head_direction,
                "lighting":        event.lighting,
                "screenshot_path": event.screenshot_path,
            })

    def get_summary(self) -> dict:
        """Return a structured summary of the session."""
        duration = time.time() - self.start_time
        event_counts = {}
        for e in self.events:
            event_counts[e.event_type] = event_counts.get(e.event_type, 0) + 1

        return {
            "session_id":    self.session_id,
            "start_time":    datetime.fromtimestamp(self.start_time).strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec":  round(duration, 1),
            "total_events":  len(self.events),
            "event_breakdown": event_counts,
            "csv_path":      str(self.csv_path),
            "risk_score":    self._compute_risk_score(),
        }

    def _compute_risk_score(self) -> str:
        n = len(self.events)
        if n == 0:    return "LOW"
        if n <= 5:    return "MEDIUM"
        if n <= 15:   return "HIGH"
        return "CRITICAL"

    def get_dataframe(self) -> pd.DataFrame:
        if self.csv_path.exists():
            return pd.read_csv(self.csv_path)
        return pd.DataFrame(columns=CSV_FIELDS)

    def get_csv_bytes(self) -> bytes:
        if self.csv_path.exists():
            return self.csv_path.read_bytes()
        return b""
