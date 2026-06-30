# 🖐 Hand Gesture Recognition

Real-time hand gesture recognition system using **Python**, **OpenCV**, and **MediaPipe**. Detects hand landmarks from a live webcam feed, classifies gestures using geometric rules, and maps them to media control actions.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange)

---

## ✨ Features

| Gesture       | Action         | Description                        |
|:--------------|:---------------|:-----------------------------------|
| ✋ Open Palm   | Play / Pause   | All five fingers extended           |
| 👍 Thumbs Up   | Volume Up      | Only thumb extended, pointing up    |
| 👎 Thumbs Down | Volume Down    | Only thumb extended, pointing down  |
| ✊ Fist         | Mute           | All fingers curled                  |
| ✌️ Peace        | Next Track     | Index + middle fingers extended     |
| 👆 Pointing     | Previous Track | Only index finger extended          |

- **21-point hand landmark** detection via MediaPipe Hands
- **Rule-based geometric classification** (finger extension angles + distances)
- **Bounding boxes** and **gesture labels** overlaid on the live feed
- **FPS counter** and on-screen gesture guide
- **Optional system media control** via `pyautogui` key simulation
- **Cooldown timer** to prevent action spamming
- Supports **multiple hands** simultaneously

---

## 📁 Project Structure

```
Hand Gesture Recognition/
├── hand_detector.py        # MediaPipe landmark detection wrapper
├── gesture_classifier.py   # Rule-based gesture classification
├── actions.py              # Gesture → action mapping + key simulation
├── main.py                 # Real-time webcam demo (entry point)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 🚀 Setup

### Prerequisites
- Python 3.8 or higher
- A webcam

### Installation

```bash
# 1. Navigate to the project directory
cd "Hand Gesture Recognition"

# 2. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** `pyautogui` is optional. The system works without it — gestures will simply be logged to the console without simulating actual key-presses.

---

## 🎮 Usage

### Basic Mode (console output only)
```bash
python main.py
```

### With System Media Control
```bash
python main.py --system-control
```

### All Options
```bash
python main.py --help
```

| Flag                | Default | Description                               |
|:--------------------|:--------|:------------------------------------------|
| `--camera`          | `0`     | Camera device index                        |
| `--width`           | `1280`  | Capture width in pixels                    |
| `--height`          | `720`   | Capture height in pixels                   |
| `--system-control`  | off     | Simulate actual media key-presses          |
| `--cooldown`        | `1.5`   | Seconds between consecutive action triggers|
| `--max-hands`       | `2`     | Maximum number of hands to detect          |

### Controls
- Press **`q`** or **`Esc`** to quit the application.

---

## 🔧 How It Works

### 1. Hand Detection (`hand_detector.py`)
Wraps MediaPipe's Hands solution to detect up to 2 hands per frame. Returns normalised and pixel-space landmarks, handedness ("Left" / "Right"), and a padded bounding box.

### 2. Gesture Classification (`gesture_classifier.py`)
Uses **geometric heuristics** to determine finger states:
- **Finger extension** is checked via the angle at the DIP joint (> 150° = extended) and by comparing fingertip-to-wrist distance vs. PIP-to-wrist distance.
- **Thumb extension** uses the angle at the IP joint.
- Gestures are then composed from combinations of finger states (e.g., all extended = Open Palm).

### 3. Action Mapping (`actions.py`)
Each gesture string maps to a human-readable action. A **cooldown timer** prevents the same action from firing repeatedly. If `pyautogui` is installed and `--system-control` is enabled, actions simulate real media key-presses.

### 4. Main Loop (`main.py`)
The classic **capture → detect → classify → act → display** pipeline:
1. Read a frame from the webcam and mirror it.
2. Detect hands and extract landmarks.
3. Classify each hand's gesture.
4. Trigger the mapped action (with cooldown).
5. Draw landmarks, bounding boxes, labels, and HUD.

---

## ➕ Adding a New Gesture

1. **Define the geometry** in `gesture_classifier.py`:
   ```python
   def _is_rock_on(self) -> bool:
       """Index and pinky extended, middle, ring, and thumb curled."""
       return (
           self._index_open
           and self._pinky_open
           and not self._middle_open
           and not self._ring_open
           and not self._thumb_open
       )
   ```

2. **Add the check** to `GestureClassifier.classify()` (order matters — first match wins):
   ```python
   if self._is_rock_on():
       return "Rock On"
   ```

3. **Map it to an action** in `actions.py`:
   ```python
   GESTURE_ACTION_MAP["Rock On"] = "Shuffle"
   ACTION_KEY_MAP["Shuffle"] = "s"  # optional key simulation
   ```

---

## 🛠 Troubleshooting

| Issue | Solution |
|:------|:---------|
| Camera not found | Try `--camera 1` or check device manager |
| Low FPS | Reduce resolution with `--width 640 --height 480` |
| `pyautogui` import error | Install it: `pip install pyautogui` (optional) |
| Gestures not detected | Ensure good lighting and your full hand is visible |
| Actions firing too fast | Increase `--cooldown` (e.g., `--cooldown 2.0`) |

---

## 📜 License

This project is provided for educational purposes. Feel free to modify and distribute.
