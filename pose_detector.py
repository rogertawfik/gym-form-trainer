"""pose_detector.py
Utilities for MediaPipe-based pose detection and landmark extraction.

Provides a PoseDetector class that wraps MediaPipe Pose and returns
landmarks and annotated images for downstream analysis.
"""
from typing import List, Optional, Tuple
import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception:
    mp = None


class PoseDetector:
    """Wraps MediaPipe Pose to detect landmarks in image frames.

    Attributes:
        static_image_mode: whether to run in static image mode.
        model_complexity: model complexity for MediaPipe Pose.
        min_detection_confidence: min confidence for detection.
        min_tracking_confidence: min confidence for tracking.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        if mp is None:
            raise ImportError(
                "mediapipe is required for PoseDetector. Install with `pip install mediapipe`"
            )
        self.mp_pose = mp.solutions.pose
        self.drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[List[Tuple[float, float, float, float]]]]:
        """Process a BGR `frame` and return (annotated_frame, landmarks).

        Landmarks are returned as a list of (x, y, z, visibility) in pixel coordinates (x,y),
        normalized depth z, and visibility as provided by MediaPipe. If no pose detected,
        returns (annotated_frame, None).
        """
        if frame is None:
            raise ValueError("frame is None")

        if len(frame.shape) == 2:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        else:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
        results = self.pose.process(image_rgb)
        annotated = frame.copy()

        if not results.pose_landmarks:
            return annotated, None

        image_height, image_width = frame.shape[:2]
        landmarks = []
        for lm in results.pose_landmarks.landmark:
            x_px = lm.x * image_width
            y_px = lm.y * image_height
            z = lm.z
            visibility = lm.visibility
            landmarks.append((x_px, y_px, z, visibility))

        # Draw landmarks and connections for visualization
        self.drawing.draw_landmarks(
            annotated,
            results.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            self.drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            self.drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
        )

        return annotated, landmarks

    def close(self) -> None:
        """Release any MediaPipe resources."""
        if hasattr(self, 'pose') and self.pose is not None:
            self.pose.close()
