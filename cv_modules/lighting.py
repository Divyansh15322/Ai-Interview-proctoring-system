"""
Lighting Condition Analysis Module
Analyzes frame brightness, contrast, and uniformity to flag
poor lighting that could affect face detection reliability.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from enum import Enum


class LightingLevel(str, Enum):
    TOO_DARK   = "Too Dark"
    OPTIMAL    = "Optimal"
    TOO_BRIGHT = "Too Bright"
    UNEVEN     = "Uneven Lighting"


@dataclass
class LightingResult:
    mean_brightness: float       # 0–255
    std_brightness: float        # spatial uniformity
    contrast: float              # RMS contrast
    level: LightingLevel
    annotated_frame: np.ndarray
    is_suspicious: bool = False
    reason: str = ""


class LightingAnalyzer:
    """
    Analyzes luminance of the frame using HSV color space.
    Thresholds are calibrated for webcam interview conditions.
    """

    DARK_THRESHOLD    = 50.0
    BRIGHT_THRESHOLD  = 220.0
    UNEVEN_THRESHOLD  = 60.0   # high std dev in luminance

    def analyze(self, frame: np.ndarray) -> LightingResult:
        annotated = frame.copy()

        # Convert to HSV and extract Value channel (luminance proxy)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2].astype(np.float32)

        mean_brightness = float(np.mean(v_channel))
        std_brightness  = float(np.std(v_channel))

        # RMS contrast
        contrast = float(np.sqrt(np.mean((v_channel - mean_brightness) ** 2)))

        # Classify lighting
        is_suspicious = False
        reason = ""

        if mean_brightness < self.DARK_THRESHOLD:
            level = LightingLevel.TOO_DARK
            is_suspicious = True
            reason = f"Poor lighting — too dark (brightness={mean_brightness:.1f})"
        elif mean_brightness > self.BRIGHT_THRESHOLD:
            level = LightingLevel.TOO_BRIGHT
            is_suspicious = True
            reason = f"Poor lighting — overexposed (brightness={mean_brightness:.1f})"
        elif std_brightness > self.UNEVEN_THRESHOLD:
            level = LightingLevel.UNEVEN
            is_suspicious = True
            reason = f"Uneven lighting (std={std_brightness:.1f})"
        else:
            level = LightingLevel.OPTIMAL

        # Draw lighting meter on frame
        self._draw_lighting_overlay(annotated, mean_brightness, level, is_suspicious)

        return LightingResult(
            mean_brightness=round(mean_brightness, 2),
            std_brightness=round(std_brightness, 2),
            contrast=round(contrast, 2),
            level=level,
            annotated_frame=annotated,
            is_suspicious=is_suspicious,
            reason=reason,
        )

    def _draw_lighting_overlay(
        self,
        frame: np.ndarray,
        brightness: float,
        level: LightingLevel,
        is_suspicious: bool,
    ):
        h, w = frame.shape[:2]
        bar_x, bar_y = w - 30, 20
        bar_h = 150

        # Background bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 20, bar_y + bar_h), (50, 50, 50), -1)

        # Fill level
        fill_h = int((brightness / 255.0) * bar_h)
        fill_color = (0, 255, 0) if not is_suspicious else (0, 0, 255)
        cv2.rectangle(
            frame,
            (bar_x, bar_y + bar_h - fill_h),
            (bar_x + 20, bar_y + bar_h),
            fill_color, -1
        )

        # Label
        color = (0, 200, 0) if not is_suspicious else (0, 0, 255)
        cv2.putText(
            frame, f"Light: {level.value}", (bar_x - 110, bar_y + bar_h + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )
