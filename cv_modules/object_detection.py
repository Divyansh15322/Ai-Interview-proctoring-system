"""
Object Detection Module
Uses YOLOv8 (ultralytics) to detect prohibited objects during interviews.
Primary targets: mobile phones, books, earphones, laptops (secondary device).
Falls back gracefully if YOLO model is unavailable.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# COCO class IDs for objects of interest
PROHIBITED_CLASSES = {
    67: "mobile phone",
    73: "book",
    63: "laptop",
    76: "remote",
}

SUSPICIOUS_CLASSES = {
    67: "mobile phone",
    63: "laptop (secondary)",
}


@dataclass
class DetectedObject:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class ObjectDetectionResult:
    detected_objects: List[DetectedObject]
    annotated_frame: np.ndarray
    is_suspicious: bool = False
    reason: str = ""
    model_available: bool = True


class ObjectDetector:
    """
    YOLOv8-based detector for prohibited objects.
    Loads model lazily and handles missing weights gracefully.
    """

    CONF_THRESHOLD = 0.45
    IOU_THRESHOLD  = 0.45

    def __init__(self, model_path: str = "yolov8n.pt"):
        self.model = None
        self.model_available = False
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.model_available = True
            logger.info(f"YOLOv8 model loaded: {model_path}")
        except Exception as e:
            logger.warning(f"YOLOv8 unavailable: {e}. Object detection disabled.")
            self.model_available = False

    def detect(self, frame: np.ndarray) -> ObjectDetectionResult:
        annotated = frame.copy()

        if not self.model_available or self.model is None:
            cv2.putText(
                annotated, "Object Detection: Unavailable", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1
            )
            return ObjectDetectionResult(
                detected_objects=[],
                annotated_frame=annotated,
                model_available=False,
            )

        results = self.model(
            frame,
            conf=self.CONF_THRESHOLD,
            iou=self.IOU_THRESHOLD,
            classes=list(PROHIBITED_CLASSES.keys()),
            verbose=False,
        )

        detected: List[DetectedObject] = []

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in PROHIBITED_CLASSES:
                    continue

                conf  = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                name = PROHIBITED_CLASSES[cls_id]

                detected.append(DetectedObject(
                    class_id=cls_id,
                    class_name=name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                ))

                color = (0, 0, 255) if cls_id in SUSPICIOUS_CLASSES else (0, 165, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"{name} {conf:.2f}"
                cv2.putText(
                    annotated, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

        suspicious_found = [d for d in detected if d.class_id in SUSPICIOUS_CLASSES]
        is_suspicious = len(suspicious_found) > 0
        reason = ""

        if is_suspicious:
            names = [d.class_name for d in suspicious_found]
            reason = f"Prohibited object detected: {', '.join(names)}"
            cv2.putText(
                annotated, f"⚠ {reason}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
            )

        return ObjectDetectionResult(
            detected_objects=detected,
            annotated_frame=annotated,
            is_suspicious=is_suspicious,
            reason=reason,
            model_available=True,
        )
