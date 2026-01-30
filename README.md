# Gym Form Trainer

AI-powered exercise form analyzer with real-time feedback

## Features
- **Real-time pose detection:** Uses MediaPipe Pose to detect body landmarks from a webcam.
- **Automatic rep counting:** Rule-based rep counting for supported exercises.
- **Form analysis for 3 exercises:** Squats, Bicep Curls, and Push-ups with rep-by-rep checks.
- **Color-coded feedback:** Visual overlays (green/yellow/red) highlight good, questionable, or poor form.
- **Smoothed tracking:** Simple smoothing to reduce jitter and false positives.

## How It Works
1. Pose detection — the webcam feed is processed by MediaPipe to extract key body landmarks.
2. Angle calculation — joint angles are computed using vector math between landmarks.
3. Form analysis — rule-based checks evaluate angles and positions against thresholds.
4. Rep counting — a small state machine tracks motion cycles and counts reps.
5. Visual feedback — results are drawn on the frame (colors, text, and guidance).

## Quick Start

### Prerequisites
- Python 3.8–3.11
- Webcam

### Installation
```bash
git clone https://github.com/rogertawfik/gym-form-trainer.git
cd gym-form-trainer
python -m venv .venv
```

Activate the virtual environment (Windows PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### Run
```bash
python main.py
```

## Controls
- `1` — Squat mode
- `2` — Bicep Curl mode
- `3` — Push-up mode
- `Q` or `q` — Quit
- `f` — Cycle view modes: windowed (1280×720) → windowed-fullscreen (resized to screen) → fullscreen

Note: view-mode behavior uses Windows APIs to read screen size and OpenCV fullscreen properties; behavior may vary on Linux and macOS.

## Project Structure
- `main.py` — Real-time capture loop, UI overlay, and input handling
- `pose_detector.py` — MediaPipe Pose wrapper and landmark utilities
- `form_analyzer.py` — Angle calculations, smoothing, rule-based checks, and rep counting
- `requirements.txt` — Python dependencies

## Exercises Supported
- **Squat:** knee alignment, squat depth, torso angle, and hip/knee coordination
- **Bicep Curl:** elbow stability, wrist alignment, and full range of motion
- **Push-up:** elbow angle, body alignment (straight line), and chest descent consistency

## Technical Details
- **Technologies:** MediaPipe, OpenCV, NumPy
- **Key algorithms:**
	- Angle calculation using vector math between 2D landmarks
	- Smoothing (e.g., exponential moving average) to reduce landmark jitter
	- Simple state machine for rep detection (up/down thresholds)

## Future Enhancements
- [ ] ML-based exercise classifier (to detect many more exercises)
- [ ] Workout logging & export (CSV/JSON)
- [ ] Add more exercises (lunges, overhead press, rows, etc.)
- [ ] Audio feedback & coaching cues
- [ ] Calibration mode for user-specific thresholds

## Author
- **Roger Tawfik** — GitHub: @rogertawfik — Email: tawfikroger@gmail.com

---

This project is for educational purposes. Consult a certified trainer for proper form.

