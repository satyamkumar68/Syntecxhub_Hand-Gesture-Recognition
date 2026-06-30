"""
actions.py – Gesture-to-action mapping and (optional) system media control.

Maps recognised gesture labels to demo actions.  By default, actions are
printed to the console.  If ``pyautogui`` is available *and* the user opts
in (``enable_system_control=True``), the actions simulate real key-presses:

  • Open Palm   → Play / Pause  (media play/pause key)
  • Thumbs Up   → Volume Up
  • Thumbs Down → Volume Down
  • Fist        → Mute
  • Peace       → Next Track
  • Pointing    → Previous Track

Adding a new action:
    1. Add a key to :pyattr:`ActionMapper.GESTURE_ACTION_MAP`.
    2. If system control is desired, add a corresponding entry in
       :pyattr:`ActionMapper.ACTION_KEY_MAP`.
"""

from __future__ import annotations

import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Try importing pyautogui; gracefully degrade if unavailable.
try:
    import pyautogui
    _HAS_PYAUTOGUI = True
except ImportError:
    _HAS_PYAUTOGUI = False


class ActionMapper:
    """Translate gesture labels into actions (log + optional key simulation).

    Parameters
    ----------
    enable_system_control : bool
        If True **and** pyautogui is installed, simulate actual key-presses.
    cooldown : float
        Minimum seconds between consecutive action triggers to prevent
        spamming (default 1.0 s).
    """

    # Gesture label → human-readable action string
    GESTURE_ACTION_MAP: dict[str, str] = {
        "Open Palm":   "Play/Pause",
        "Fist":        "Mute",
        "Thumbs Up":   "Volume Up",
        "Thumbs Down": "Volume Down",
        "Peace":       "Next Track",
        "Pointing":    "Previous Track",
    }

    # Action string → pyautogui hotkey sequence
    ACTION_KEY_MAP: dict[str, str] = {
        "Play/Pause":     "playpause",
        "Mute":           "volumemute",
        "Volume Up":      "volumeup",
        "Volume Down":    "volumedown",
        "Next Track":     "nexttrack",
        "Previous Track": "prevtrack",
    }

    def __init__(
        self,
        enable_system_control: bool = False,
        cooldown: float = 1.0,
    ):
        self._system_control = enable_system_control and _HAS_PYAUTOGUI
        self._cooldown = cooldown
        self._last_trigger: dict[str, float] = {}

        if enable_system_control and not _HAS_PYAUTOGUI:
            logger.warning(
                "pyautogui is not installed – system control disabled. "
                "Install it with: pip install pyautogui"
            )

    def map(self, gesture: str) -> Optional[str]:
        """Return the action string for *gesture*, or ``None`` if unmapped.

        Parameters
        ----------
        gesture : str
            A gesture label (e.g., ``"Thumbs Up"``).

        Returns
        -------
        str | None
            The action string, or None if the gesture has no mapping.
        """
        return self.GESTURE_ACTION_MAP.get(gesture)

    def trigger(self, gesture: str) -> Optional[str]:
        """Map a gesture to an action and, if allowed, execute it.

        Respects the cooldown timer to prevent rapid re-triggering.

        Parameters
        ----------
        gesture : str
            A gesture label.

        Returns
        -------
        str | None
            The action that was triggered, or None if on cooldown / unmapped.
        """
        action = self.map(gesture)
        if action is None:
            return None

        now = time.time()
        last = self._last_trigger.get(action, 0.0)
        if now - last < self._cooldown:
            return None  # still in cooldown

        self._last_trigger[action] = now
        logger.info("Gesture: %-15s -> Action: %s", gesture, action)
        print(f"  >> ACTION TRIGGERED: {action}")

        # Simulate key-press if enabled
        if self._system_control:
            key = self.ACTION_KEY_MAP.get(action)
            if key:
                pyautogui.press(key)
                logger.debug("Simulated key press: %s", key)

        return action
