"""
Frame Processing Pipeline Service
Orchestrates all CV modules in a single pass per frame.
Merges annotations and aggregates suspicious event flags.
Designed to run in a background thread with minimal blocking.
"""

import cv2
import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Optional
import threading

from cv_modules.face import FaceDetector
from cv_modules.head_pose import HeadPoseEstimator
from cv_modules.object_detection import ObjectDetector
from cv_modules.lighting import LightingAnalyzer


@dataclass
class PipelineResult:
    timestamp: float
    frame: np.ndarray
    face_count: int
    head_direction: str
    lighting_level: str
    detected_objects: List[str]
    suspicious_events: List[str]
    is_suspicious: bool
    pitch: float = 0.0
    yaw: float   = 0.0


class ProcessingPipeline:
    """
    Thread-safe frame processing pipeline.
    Each call to process() returns a fully annotated frame
    with merged detections from all CV modules.
    """

    def __init__(self, yolo_model_path: str = "yolov8n.pt"):
        self.face_detector   = FaceDetector()
        self.pose_estimator  = HeadPoseEstimator()
        self.object_detector = ObjectDetector(model_path=yolo_model_path)
        self.lighting_analyzer = LightingAnalyzer()
        self._lock = threading.Lock()

    def process(self, frame: np.ndarray) -> PipelineResult:
        """
        Run all detection modules on a single frame.
        Annotations are composited onto one output frame.
        """
        with self._lock:
            start = time.time()

            # ── 1. Face Detection ──────────────────────────────────────────
            face_result = self.face_detector.detect(frame)
            working_frame = face_result.annotated_frame

            # ── 2. Head Pose (only if exactly one face present) ────────────
            pitch, yaw, head_direction = 0.0, 0.0, "Unknown"
            pose_suspicious = False
            pose_reason = ""

            if face_result.face_count == 1:
                pose_result = self.pose_estimator.estimate(working_frame)
                if pose_result:
                    working_frame  = pose_result.annotated_frame
                    pitch          = pose_result.pitch
                    yaw            = pose_result.yaw
                    head_direction = pose_result.direction
                    pose_suspicious = pose_result.is_suspicious
                    pose_reason    = pose_result.reason

            # ── 3. Object Detection ────────────────────────────────────────
            obj_result = self.object_detector.detect(working_frame)
            working_frame = obj_result.annotated_frame
            detected_objects = [d.class_name for d in obj_result.detected_objects]

            # ── 4. Lighting Analysis ───────────────────────────────────────
            light_result = self.lighting_analyzer.analyze(working_frame)
            working_frame = light_result.annotated_frame

            # ── 5. Composite HUD ───────────────────────────────────────────
            working_frame = self._draw_hud(
                working_frame,
                face_count=face_result.face_count,
                head_direction=head_direction,
                lighting=light_result.level.value,
                proc_ms=(time.time() - start) * 1000,
            )

            # ── 6. Aggregate Suspicious Events ────────────────────────────
            suspicious_events: List[str] = []
            if face_result.is_suspicious:
                suspicious_events.append(face_result.reason)
            if pose_suspicious:
                suspicious_events.append(pose_reason)
            if obj_result.is_suspicious:
                suspicious_events.append(obj_result.reason)
            if light_result.is_suspicious:
                suspicious_events.append(light_result.reason)

            return PipelineResult(
                timestamp=start,
                frame=working_frame,
                face_count=face_result.face_count,
                head_direction=head_direction,
                lighting_level=light_result.level.value,
                detected_objects=detected_objects,
                suspicious_events=suspicious_events,
                is_suspicious=len(suspicious_events) > 0,
                pitch=pitch,
                yaw=yaw,
            )

    def _draw_hud(
        self,
        frame: np.ndarray,
        face_count: int,
        head_direction: str,
        lighting: str,
        proc_ms: float,
    ) -> np.ndarray:
        """Draw semi-transparent HUD overlay with key stats."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Top-left info panel background
        cv2.rectangle(overlay, (0, 0), (260, 100), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        face_color = (0, 255, 0) if face_count == 1 else (0, 0, 255)
        cv2.putText(frame, f"Faces: {face_count}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, face_color, 2)
        cv2.putText(frame, f"Gaze:  {head_direction}", (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Light: {lighting}", (10, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Proc: {proc_ms:.1f}ms", (10, 91),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)

        # Recording indicator
        cv2.circle(frame, (w - 20, 20), 8, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - 55, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        return frame

    def release(self):
        self.face_detector.release()
        self.pose_estimator.release()
