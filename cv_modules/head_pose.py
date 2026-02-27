"""
Head Pose Estimation Module
Uses MediaPipe Face Mesh + geometric projection to estimate
yaw (left/right), pitch (up/down), and roll from 3D facial landmarks.
"""

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class HeadPoseResult:
    pitch: float        # Up (+) / Down (-)
    yaw: float          # Right (+) / Left (-)
    roll: float         # Tilt
    direction: str      # "Forward", "Left", "Right", "Down", "Up"
    annotated_frame: np.ndarray
    is_suspicious: bool = False
    reason: str = ""


# Canonical 3D model points for pose estimation (generic face model)
MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),      # Nose tip
    (0.0,   -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),    # Left eye corner
    (225.0,  170.0, -135.0),    # Right eye corner
    (-150.0, -150.0, -125.0),   # Left mouth corner
    (150.0,  -150.0, -125.0),   # Right mouth corner
], dtype=np.float64)

# Corresponding MediaPipe landmark indices
LANDMARK_INDICES = [1, 152, 263, 33, 287, 57]


class HeadPoseEstimator:
    """
    Estimates head orientation (yaw/pitch/roll) using PnP algorithm
    on MediaPipe Face Mesh 3D landmarks.
    """

    YAW_THRESHOLD   = 20.0   # degrees
    PITCH_THRESHOLD = 20.0   # degrees

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _get_camera_matrix(self, frame_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        h, w = frame_shape[:2]
        focal = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal, 0,     center[0]],
            [0,     focal, center[1]],
            [0,     0,     1        ],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        return camera_matrix, dist_coeffs

    def estimate(self, frame: np.ndarray) -> Optional[HeadPoseResult]:
        annotated = frame.copy()
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return HeadPoseResult(
                pitch=0, yaw=0, roll=0,
                direction="Unknown",
                annotated_frame=annotated,
                is_suspicious=False,
                reason="No face for pose estimation",
            )

        landmarks = results.multi_face_landmarks[0].landmark
        image_points = np.array([
            (landmarks[idx].x * w, landmarks[idx].y * h)
            for idx in LANDMARK_INDICES
        ], dtype=np.float64)

        camera_matrix, dist_coeffs = self._get_camera_matrix(frame.shape)
        success, rotation_vec, translation_vec = cv2.solvePnP(
            MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        rmat, _ = cv2.Rodrigues(rotation_vec)
        proj_matrix = np.hstack((rmat, translation_vec))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

        pitch = float(euler_angles[0])
        yaw   = float(euler_angles[1])
        roll  = float(euler_angles[2])

        # Determine gaze direction
        direction = "Forward"
        is_suspicious = False
        reason = ""

        if abs(yaw) > self.YAW_THRESHOLD:
            direction = "Right" if yaw > 0 else "Left"
            is_suspicious = True
            reason = f"Head turned {direction} (yaw={yaw:.1f}°)"
        elif pitch < -self.PITCH_THRESHOLD:
            direction = "Down"
            is_suspicious = True
            reason = f"Head looking Down (pitch={pitch:.1f}°) — possible reading"
        elif pitch > self.PITCH_THRESHOLD:
            direction = "Up"

        # Draw nose-to-chin direction vector
        nose_tip = (int(image_points[0][0]), int(image_points[0][1]))
        chin     = (int(image_points[1][0]), int(image_points[1][1]))
        color = (0, 255, 0) if not is_suspicious else (0, 0, 255)
        cv2.arrowedLine(annotated, nose_tip, chin, color, 2, tipLength=0.3)

        # Overlay angles
        cv2.putText(annotated, f"Yaw:   {yaw:+.1f}", (10, h - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(annotated, f"Pitch: {pitch:+.1f}", (10, h - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(annotated, f"Roll:  {roll:+.1f}", (10, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        direction_color = (0, 200, 0) if direction == "Forward" else (0, 0, 255)
        cv2.putText(annotated, f"Gaze: {direction}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, direction_color, 2)

        return HeadPoseResult(
            pitch=round(pitch, 2),
            yaw=round(yaw, 2),
            roll=round(roll, 2),
            direction=direction,
            annotated_frame=annotated,
            is_suspicious=is_suspicious,
            reason=reason,
        )

    def release(self):
        self.face_mesh.close()
