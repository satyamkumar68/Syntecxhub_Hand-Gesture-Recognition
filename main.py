"""
main.py – Real-time hand gesture recognition demo.

Combines HandDetector, GestureClassifier, and ActionMapper to process a
live webcam feed, overlay landmarks and gesture labels, and trigger
mapped actions.

Usage::

    python main.py                    # basic mode (actions printed only)
    python main.py --system-control   # also simulate media key-presses
    python main.py --camera 1         # use a different camera index

Press **q** or **Esc** to quit.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2

from hand_detector import HandDetector
from gesture_classifier import GestureClassifier
from actions import ActionMapper


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time Hand Gesture Recognition",
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Capture width in pixels (default: 1280).",
    )
    parser.add_argument(
        "--height", type=int, default=720,
        help="Capture height in pixels (default: 720).",
    )
    parser.add_argument(
        "--system-control", action="store_true",
        help="Enable actual media key simulation via pyautogui.",
    )
    parser.add_argument(
        "--cooldown", type=float, default=1.5,
        help="Seconds between consecutive action triggers (default: 1.5).",
    )
    parser.add_argument(
        "--max-hands", type=int, default=2,
        help="Maximum number of hands to detect (default: 2).",
    )
    return parser.parse_args()


def draw_hud(frame, fps: float) -> None:
    """Draw a heads-up display with FPS and instructions."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(
        frame, f"FPS: {fps:.1f}", (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2,
    )
    cv2.putText(
        frame, "Press 'q' to quit", (w - 220, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
    )

    # Gesture guide at bottom
    guide = [
        "Open Palm: Play/Pause",
        "Thumbs Up: Vol+",
        "Fist: Mute",
        "Peace: Next",
        "Pointing: Prev",
    ]
    y_start = h - 20
    for i, text in enumerate(reversed(guide)):
        cv2.putText(
            frame, text, (10, y_start - i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1,
        )


def main() -> None:
    """Entry point: capture → detect → classify → act → display loop."""
    args = parse_args()

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    # Initialise components
    detector = HandDetector(
        max_num_hands=args.max_hands,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )
    classifier = GestureClassifier()
    mapper = ActionMapper(
        enable_system_control=args.system_control,
        cooldown=args.cooldown,
    )

    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print("\n" + "=" * 55)
    print("   [*] Hand Gesture Recognition - Live Demo")
    print("=" * 55)
    print(f"  Camera      : {args.camera}")
    print(f"  Resolution  : {args.width}x{args.height}")
    print(f"  System ctrl : {'ON' if args.system_control else 'OFF'}")
    print(f"  Cooldown    : {args.cooldown}s")
    print("=" * 55 + "\n")

    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to grab frame - retrying...")
                continue

            # Mirror the frame for a more natural interaction
            frame = cv2.flip(frame, 1)

            # 1. Detect hands
            hands = detector.detect(frame)

            # 2. Classify gestures
            gestures = []
            actions = []
            for hand in hands:
                gesture = classifier.classify(
                    hand.pixel_landmarks, hand.handedness
                )
                gestures.append(gesture)

                # 3. Trigger mapped action
                action = mapper.trigger(gesture)
                actions.append(action if action else mapper.map(gesture) or "")

            # 4. Draw overlays
            detector.draw(frame, hands, gesture_labels=gestures, action_labels=actions)

            # FPS calculation
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            draw_hud(frame, fps)

            # Show frame
            cv2.imshow("Hand Gesture Recognition", frame)

            # Quit on 'q' or Esc
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.release()
        print("[INFO] Resources released. Goodbye!")


if __name__ == "__main__":
    main()
