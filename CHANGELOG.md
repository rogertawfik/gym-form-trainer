# Changelog

All changes to this project will be documented in this file.

## [1.0.0] - 2026-01-29
### Added
- Real-time pose detection using MediaPipe (33 body landmarks)
- Form analysis for three exercises: squats, bicep curls, push-ups
- Automatic rep counting with two-state machine (top/bottom)
- Color-coded visual feedback: green (90–100 score), yellow (70–89), red (below 70)
- 5-frame rolling average for angle smoothing to reduce jitter
- Minimum 0.5s interval between reps to prevent double-counting
- "REP +1!" celebration overlay with fade animation
- Professional UI with semi-transparent backgrounds for readability
- Exercise selection via keyboard (1 / 2 / 3 keys)
- FPS counter for performance monitoring

### Technical
- Modular architecture: `pose_detector.py`, `form_analyzer.py`, `main.py`
- Full type hints throughout the codebase
- Comprehensive docstrings for public classes and methods
- Robust error handling for camera and pose detection failures
- MediaPipe Pose integration with configurable detection and tracking confidence thresholds


---

Generated on 2026-01-29 for release `1.0.0`.
