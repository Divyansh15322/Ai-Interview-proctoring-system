"""
Face Detection Module
Uses MediaPipe Face Detection for real-time multi-face detection.
Returns bounding boxes, face count, and annotated frames.
"""

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class FaceDetectionResult:
    face_count: int
    bounding_boxes: List[Tuple[int, int, int, int]]  # (x, y, w, h)
    confidence_scores: List[float]
    annotated_frame: np.ndarray
    is_suspicious: bool = False
    reason: str = ""


class FaceDetector:
    """
    MediaPipe-based face detector optimized for real-time interview monitoring.
    Detects face presence, absence, and multiple-face scenarios.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.6,
        model_selection: int = 0,  # 0 = short-range (<2m), 1 = full-range
    ):
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.detector = self.mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence,
            model_selection=model_selection,
        )

    def detect(self, frame: np.ndarray) -> FaceDetectionResult:
        """
        Run face detection on a single BGR frame.
        Returns a FaceDetectionResult with annotations and flags.
        """
        annotated = frame.copy()
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)

        boxes: List[Tuple[int, int, int, int]] = []
        scores: List[float] = []

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x = max(0, int(bbox.xmin * w))
                y = max(0, int(bbox.ymin * h))
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)
                boxes.append((x, y, bw, bh))
                scores.append(round(detection.score[0], 3))

                # Draw bounding box
                color = (0, 255, 0) if len(results.detections) == 1 else (0, 0, 255)
                cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
                label = f"Face {detection.score[0]:.2f}"
                cv2.putText(
                    annotated, label, (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

        face_count = len(boxes)
        is_suspicious = False
        reason = ""

        if face_count == 0:
            is_suspicious = True
            reason = "No face detected — candidate may have left screen"
            cv2.putText(
                annotated, "⚠ NO FACE DETECTED", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2
            )
        elif face_count > 1:
            is_suspicious = True
            reason = f"Multiple faces detected ({face_count}) — possible impersonation"
            cv2.putText(
                annotated, f"⚠ MULTIPLE FACES: {face_count}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2
            )

        return FaceDetectionResult(
            face_count=face_count,
            bounding_boxes=boxes,
            confidence_scores=scores,
            annotated_frame=annotated,
            is_suspicious=is_suspicious,
            reason=reason,
        )

    def release(self):
        self.detector.close()
