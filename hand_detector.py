"""
hand_detector.py – MediaPipe Hand Landmarker wrapper for real-time detection.

Uses the new MediaPipe Tasks API (mp.tasks.vision.HandLandmarker) to:
  • Detect hands in BGR frames from OpenCV.
  • Return normalised and pixel-space landmark coordinates.
  • Draw landmarks, connections, and bounding boxes on the frame.

Requires the 'hand_landmarker.task' model file in the project directory.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Optional, NamedTuple

# New Tasks API imports
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
HandLandmarksConnections = mp.tasks.vision.HandLandmarksConnections
draw_landmarks = mp.tasks.vision.drawing_utils.draw_landmarks
DrawingSpec = mp.tasks.vision.drawing_utils.DrawingSpec


class HandResult(NamedTuple):
    """Container for a single detected hand."""
    landmarks: list          # List of 21 NormalizedLandmark objects
    pixel_landmarks: list    # List of 21 (x, y) tuples in pixel coordinates
    handedness: str          # "Left" or "Right"
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)


class HandDetector:
    """Wraps MediaPipe HandLandmarker (Tasks API) for landmark detection.

    Parameters
    ----------
    model_path : str
        Path to the hand_landmarker.task model file.
    max_num_hands : int
        Maximum number of hands to detect (default 2).
    min_detection_confidence : float
        Minimum confidence for initial detection (default 0.5).
    min_tracking_confidence : float
        Minimum confidence for tracking between frames (default 0.5).
    """

    def __init__(
        self,
        model_path: str = "hand_landmarker.task",
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: '{model_path}'. "
                "Download it from: https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, bgr_frame: np.ndarray) -> List[HandResult]:
        """Detect hands in a BGR frame and return a list of HandResult.

        Parameters
        ----------
        bgr_frame : numpy.ndarray
            An OpenCV BGR image (H×W×3).

        Returns
        -------
        list[HandResult]
            One entry per detected hand.  Empty list if no hands found.
        """
        h, w, _ = bgr_frame.shape

        # Convert BGR → RGB and wrap in mp.Image
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Advance timestamp monotonically (required for VIDEO mode)
        self._frame_timestamp_ms += 33  # ~30 fps
        result = self._landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        hands: List[HandResult] = []
        if not result.hand_landmarks:
            return hands

        for hand_lms, hand_info in zip(
            result.hand_landmarks, result.handedness
        ):
            # Convert normalised landmarks → pixel coordinates
            pixel_lms = [
                (int(lm.x * w), int(lm.y * h)) for lm in hand_lms
            ]

            # Bounding box with padding
            xs = [p[0] for p in pixel_lms]
            ys = [p[1] for p in pixel_lms]
            pad = 20
            bbox = (
                max(0, min(xs) - pad),
                max(0, min(ys) - pad),
                min(w, max(xs) + pad),
                min(h, max(ys) + pad),
            )

            # Handedness label (e.g. "Left" or "Right")
            handedness = hand_info[0].category_name

            hands.append(
                HandResult(
                    landmarks=hand_lms,
                    pixel_landmarks=pixel_lms,
                    handedness=handedness,
                    bbox=bbox,
                )
            )

        return hands

    def draw(
        self,
        frame: np.ndarray,
        hand_results: List[HandResult],
        gesture_labels: Optional[List[str]] = None,
        action_labels: Optional[List[str]] = None,
    ) -> None:
        """Draw landmarks, bounding boxes, and labels on *frame* in-place.

        Parameters
        ----------
        frame : numpy.ndarray
            BGR image to annotate.
        hand_results : list[HandResult]
            Output of :meth:`detect`.
        gesture_labels : list[str] | None
            Gesture name per hand (same order as *hand_results*).
        action_labels : list[str] | None
            Action name per hand (same order as *hand_results*).
        """
        for idx, hand in enumerate(hand_results):
            # --- Draw landmarks & connections (new Tasks API) -----------------
            draw_landmarks(
                frame,
                hand.landmarks,
                HandLandmarksConnections.HAND_CONNECTIONS,
                DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=3),
                DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=1),
            )

            # --- Draw bounding box --------------------------------------------
            x1, y1, x2, y2 = hand.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # --- Gesture label ------------------------------------------------
            label_parts = [hand.handedness]
            if gesture_labels and idx < len(gesture_labels):
                label_parts.append(gesture_labels[idx])
            if action_labels and idx < len(action_labels):
                label_parts.append(f"[{action_labels[idx]}]")

            label = " | ".join(label_parts)

            # Background rectangle for text readability
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(
                frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), (0, 255, 0), -1
            )
            cv2.putText(
                frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2,
            )

    def release(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()
