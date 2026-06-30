"""
gesture_classifier.py – Rule-based gesture classification from hand landmarks.

Uses geometric heuristics (finger extension states, thumb angle, and inter-finger
distances) to classify the following gestures:

  • Open Palm    – All five fingers extended.
  • Fist         – All five fingers curled.
  • Thumbs Up    – Only the thumb is extended (pointing upward).
  • Thumbs Down  – Only the thumb is extended (pointing downward).
  • Peace / V    – Index and middle fingers extended, others curled.
  • Pointing     – Only the index finger is extended.

Adding a new gesture:
    1. Define a helper method ``_is_<gesture>(self)`` returning bool.
    2. Add the check to :meth:`classify` (order matters – first match wins).
"""

from __future__ import annotations

import math
from typing import List, Tuple

# MediaPipe hand landmark indices (for readability)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


class GestureClassifier:
    """Classify hand gestures from 21 pixel-coordinate landmarks.

    Usage::

        classifier = GestureClassifier()
        gesture = classifier.classify(pixel_landmarks, handedness="Right")
    """

    # Label constants
    OPEN_PALM = "Open Palm"
    FIST = "Fist"
    THUMBS_UP = "Thumbs Up"
    THUMBS_DOWN = "Thumbs Down"
    PEACE = "Peace"
    POINTING = "Pointing"
    UNKNOWN = "Unknown"

    def classify(
        self,
        landmarks: List[Tuple[int, int]],
        handedness: str = "Right",
    ) -> str:
        """Return the gesture label for a set of 21 (x, y) landmarks.

        Parameters
        ----------
        landmarks : list[tuple[int, int]]
            21 pixel-coordinate (x, y) pairs in MediaPipe hand landmark order.
        handedness : str
            "Left" or "Right" — needed to evaluate thumb direction correctly.

        Returns
        -------
        str
            One of the class-level label constants.
        """
        self._lm = landmarks
        self._handedness = handedness

        # Compute per-finger extension state (True = extended)
        self._thumb_open = self._is_thumb_extended()
        self._index_open = self._is_finger_extended(INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
        self._middle_open = self._is_finger_extended(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
        self._ring_open = self._is_finger_extended(RING_MCP, RING_PIP, RING_DIP, RING_TIP)
        self._pinky_open = self._is_finger_extended(PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)

        fingers = [
            self._thumb_open,
            self._index_open,
            self._middle_open,
            self._ring_open,
            self._pinky_open,
        ]
        open_count = sum(fingers)

        # --- Classification (order matters: most specific first) --------------

        # Thumbs Up / Down: only thumb extended, thumb tip above/below wrist
        if self._is_thumbs_up():
            return self.THUMBS_UP
        if self._is_thumbs_down():
            return self.THUMBS_DOWN

        # Peace / V sign: index + middle extended, others curled
        if self._is_peace():
            return self.PEACE

        # Pointing: only index finger extended
        if self._is_pointing():
            return self.POINTING

        # Open palm: all five fingers extended
        if open_count == 5:
            return self.OPEN_PALM

        # Fist: no fingers extended
        if open_count == 0:
            return self.FIST

        return self.UNKNOWN

    # ------------------------------------------------------------------
    # Finger-state helpers
    # ------------------------------------------------------------------

    def _is_thumb_extended(self) -> bool:
        """Check if the thumb is extended using the angle at the IP joint."""
        # Thumb is special: compare tip-to-MCP distance vs IP-to-MCP distance
        # and additionally check the angle formed at the IP joint.
        angle = self._angle(
            self._lm[THUMB_MCP], self._lm[THUMB_IP], self._lm[THUMB_TIP]
        )
        # An extended thumb has a relatively straight angle at IP (> 150°)
        return angle > 150

    def _is_finger_extended(self, mcp: int, pip: int, dip: int, tip: int) -> bool:
        """Check if a non-thumb finger is extended.

        A finger is considered extended when:
          1. The PIP-DIP-TIP angle is > 150° (finger is straight).
          2. The tip is further from the wrist than the PIP joint.
        """
        angle = self._angle(self._lm[pip], self._lm[dip], self._lm[tip])
        tip_dist = self._dist(self._lm[WRIST], self._lm[tip])
        pip_dist = self._dist(self._lm[WRIST], self._lm[pip])
        return angle > 150 and tip_dist > pip_dist

    # ------------------------------------------------------------------
    # Gesture-specific helpers
    # ------------------------------------------------------------------

    def _is_thumbs_up(self) -> bool:
        """Thumb extended upward, all other fingers curled."""
        if not self._thumb_open:
            return False
        others_curled = not any([
            self._index_open, self._middle_open, self._ring_open, self._pinky_open
        ])
        if not others_curled:
            return False
        # Thumb tip should be above (lower y) the thumb MCP
        return self._lm[THUMB_TIP][1] < self._lm[THUMB_MCP][1]

    def _is_thumbs_down(self) -> bool:
        """Thumb extended downward, all other fingers curled."""
        if not self._thumb_open:
            return False
        others_curled = not any([
            self._index_open, self._middle_open, self._ring_open, self._pinky_open
        ])
        if not others_curled:
            return False
        # Thumb tip should be below (higher y) the thumb MCP
        return self._lm[THUMB_TIP][1] > self._lm[THUMB_MCP][1]

    def _is_peace(self) -> bool:
        """Index and middle extended, ring, pinky, and thumb curled."""
        return (
            self._index_open
            and self._middle_open
            and not self._ring_open
            and not self._pinky_open
            and not self._thumb_open
        )

    def _is_pointing(self) -> bool:
        """Only the index finger is extended."""
        return (
            self._index_open
            and not self._middle_open
            and not self._ring_open
            and not self._pinky_open
            and not self._thumb_open
        )

    # ------------------------------------------------------------------
    # Geometry utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _dist(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Euclidean distance between two 2-D points."""
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def _angle(a: Tuple[int, int], b: Tuple[int, int], c: Tuple[int, int]) -> float:
        """Angle (in degrees) at vertex *b* formed by segments ba and bc.

        Returns a value in [0, 180].
        """
        ba = (a[0] - b[0], a[1] - b[1])
        bc = (c[0] - b[0], c[1] - b[1])
        dot = ba[0] * bc[0] + ba[1] * bc[1]
        mag_ba = math.hypot(*ba)
        mag_bc = math.hypot(*bc)
        if mag_ba * mag_bc == 0:
            return 0.0
        cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
        return math.degrees(math.acos(cos_angle))
