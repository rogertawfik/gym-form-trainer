"""form_analyzer.py
Calculates joint angles and analyzes exercise form for squats, bicep curls, and push-ups.

Provides clear, testable functions and a `FormAnalyzer` class that returns
structured feedback suitable for real-time display.
"""
from typing import List, Optional, Tuple, Dict
import math
import time
from collections import deque
import numpy as np


def angle_between_points(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Return the angle (in degrees) at point `b` formed by points a-b-c.

    Points are 2D tuples (x, y) in pixel coordinates. Angle is in [0, 180].
    """
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    v1 = np.array([ax - bx, ay - by], dtype=float)
    v2 = np.array([cx - bx, cy - by], dtype=float)
    dot = float(np.dot(v1, v2))
    norm_prod = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if norm_prod == 0:
        return 0.0
    cos_angle = max(-1.0, min(1.0, dot / norm_prod))
    angle_rad = math.acos(cos_angle)
    return math.degrees(angle_rad)


class FormAnalyzer:
    """Analyzes landmarks for basic rule-based exercise form feedback.

    Methods return a dict containing metrics and feedback strings.
    """

    def __init__(self):
        # Enable debug prints for pushup analysis when True
        self.debug_pushup = False
        # smoothing window size for pushup elbow angle (reduce to lower lag)
        self.pushup_smoothing = 3
        # rep tracking state per exercise: {name: {'count': int, 'stage': 'top'|'bottom'|None}}
        self.rep_state = {
            'squat': {'count': 0, 'stage': None},
            'bicep_curl': {'count': 0, 'stage': None},
            'pushup': {'count': 0, 'stage': None},
        }
        # angle history for smoothing (last N frames)
        self.angle_history = {
            'squat': deque(maxlen=5),
            'bicep_curl': deque(maxlen=5),
            'pushup': deque(maxlen=self.pushup_smoothing),
        }
        # last rep timestamp to enforce minimum interval between counted reps
        self.last_rep_time = {
            'squat': 0.0,
            'bicep_curl': 0.0,
            'pushup': 0.0,
        }

    def _update_reps(self, name: str, angle: float, top_thresh: float, bottom_thresh: float, timestamp: float, min_interval: float = 0.5, larger_is_top: bool = True) -> Tuple[int, Optional[str]]:
        """Update rep count for exercise `name` using a primary `angle`.

        We count a rep when the user moves from bottom -> top (i.e., angle crosses
        above `top_thresh` after previously being below `bottom_thresh`). Returns
        (count, stage).
        """
        state = self.rep_state.get(name)
        if state is None:
            return 0, None

        stage = state['stage']
        is_top = (angle >= top_thresh) if larger_is_top else (angle <= top_thresh)
        is_bot = (angle <= bottom_thresh) if larger_is_top else (angle >= bottom_thresh)

        # initialize stage
        if stage is None:
            if is_top:
                state['stage'] = 'top'
            elif is_bot:
                state['stage'] = 'bottom'
            return state['count'], state['stage']

        # detect transition top -> bottom
        if stage == 'top' and is_bot:
            state['stage'] = 'bottom'
            return state['count'], state['stage']

        # detect transition bottom -> top => count rep (with time threshold)
        if stage == 'bottom' and is_top:
            last_time = self.last_rep_time.get(name, 0.0)
            if (timestamp - last_time) >= min_interval:
                state['count'] += 1
                self.last_rep_time[name] = timestamp
            state['stage'] = 'top'
            return state['count'], state['stage']

        return state['count'], state['stage']

    def analyze_squat(self, landmarks: Optional[List[Tuple[float, float, float, float]]], timestamp: float) -> Dict:
        """Analyze squat form using knee and hip angles.

        Expects `landmarks` as MediaPipe-style list of (x_px, y_px, z, visibility).
        Uses landmarks indices per MediaPipe Pose (0-based):
          - LEFT_HIP=23, RIGHT_HIP=24, LEFT_KNEE=25, RIGHT_KNEE=26, LEFT_ANKLE=27, RIGHT_ANKLE=28, SHOULDER=11/12
        """
        if not landmarks:
            return {"valid": False, "feedback": ["No pose detected"]}

        try:
            L_HIP = landmarks[23]
            R_HIP = landmarks[24]
            L_KNEE = landmarks[25]
            R_KNEE = landmarks[26]
            L_ANKLE = landmarks[27]
            R_ANKLE = landmarks[28]
            L_SHOULDER = landmarks[11]
            R_SHOULDER = landmarks[12]
        except Exception:
            return {"valid": False, "feedback": ["Incomplete landmarks"]}

        # Check visibility
        if any(lm[3] < 0.5 for lm in [L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_SHOULDER, R_SHOULDER]):
            return {"valid": False, "feedback": ["Low visibility of key joints"]}

        # Evaluate both sides and average
        left_knee_angle = angle_between_points(L_HIP[:2], L_KNEE[:2], L_ANKLE[:2])
        right_knee_angle = angle_between_points(R_HIP[:2], R_KNEE[:2], R_ANKLE[:2])
        knee_angle = (left_knee_angle + right_knee_angle) / 2.0

        left_hip_angle = angle_between_points(L_SHOULDER[:2], L_HIP[:2], L_KNEE[:2])
        right_hip_angle = angle_between_points(R_SHOULDER[:2], R_HIP[:2], R_KNEE[:2])
        hip_angle = (left_hip_angle + right_hip_angle) / 2.0

        # Smoothing: keep recent knee angles and average over last 5 frames
        hist = self.angle_history['squat']
        hist.append(knee_angle)
        smoothed_knee = float(sum(hist) / len(hist))

        # Update rep counting for squat using smoothed knee angle: standing (top) >=150, deep (bottom) <=100
        rep_count, rep_stage = self._update_reps('squat', smoothed_knee, top_thresh=150.0, bottom_thresh=100.0, timestamp=timestamp, min_interval=0.5)

        feedback = []
        score = 100

        # Depth check: knee angle smaller means deeper squat
        if knee_angle > 140:
            feedback.append("Squat not deep enough: bend knees more")
            score -= 30
        elif knee_angle > 100:
            feedback.append("Shallow squat: try reaching parallel depth")
            score -= 10

        # Torso check: hip angle too large (near 180) means very upright; too small means leaning
        if hip_angle < 70:
            feedback.append("Too much forward lean")
            score -= 15
        elif hip_angle > 140:
            feedback.append("Torso too upright; engage hips")
            score -= 5

        # Knee tracking relative to toes could be added (x-axis comparison)

        if not feedback:
            feedback.append("Squat form looks good")

        return {"valid": True, "knee_angle": knee_angle, "hip_angle": hip_angle, "score": max(0, score), "feedback": feedback, "reps": rep_count, "stage": rep_stage}

    def analyze_bicep_curl(self, landmarks: Optional[List[Tuple[float, float, float, float]]], timestamp: float) -> Dict:
        """Analyze bicep curl using elbow angle and range of motion.

        Uses landmarks: LEFT_SHOULDER=11, RIGHT_SHOULDER=12, LEFT_ELBOW=13, RIGHT_ELBOW=14,
        LEFT_WRIST=15, RIGHT_WRIST=16
        """
        if not landmarks:
            return {"valid": False, "feedback": ["No pose detected"]}

        try:
            L_SHOULDER = landmarks[11]
            R_SHOULDER = landmarks[12]
            L_ELBOW = landmarks[13]
            R_ELBOW = landmarks[14]
            L_WRIST = landmarks[15]
            R_WRIST = landmarks[16]
        except Exception:
            return {"valid": False, "feedback": ["Incomplete landmarks"]}

        # Check visibility
        if any(lm[3] < 0.5 for lm in [L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]):
            return {"valid": False, "feedback": ["Low visibility of key joints"]}

        # Evaluate both arms and average
        left_elbow_angle = angle_between_points(L_SHOULDER[:2], L_ELBOW[:2], L_WRIST[:2])
        right_elbow_angle = angle_between_points(R_SHOULDER[:2], R_ELBOW[:2], R_WRIST[:2])
        elbow_angle = (left_elbow_angle + right_elbow_angle) / 2.0

        # Smoothing: average elbow angle over last 5 frames for bicep curl
        hist = self.angle_history['bicep_curl']
        hist.append(elbow_angle)
        smoothed_elbow = float(sum(hist) / len(hist))

        # Update rep counting for bicep curl: bottom (arm extended) >=160, top (fully curled) <=40
        # For bicep curl, a smaller angle means 'top'
        rep_count, rep_stage = self._update_reps('bicep_curl', smoothed_elbow, top_thresh=40.0, bottom_thresh=160.0, timestamp=timestamp, min_interval=0.5, larger_is_top=False)

        feedback = []
        score = 100

        # Range of motion: top ~30-40 deg (fully curled), bottom ~160-180 deg
        is_lowering = len(hist) >= 2 and hist[-1] > hist[-2]
        if rep_stage == 'bottom' and is_lowering and 40 < elbow_angle < 140:
            feedback.append("Arm not curled enough: flex elbow more")
            score -= 30
        elif elbow_angle < 40:
            feedback.append("Avoid hyperflexing the elbow")
            score -= 10

        # Keep elbow close to torso (normalized by shoulder width)
        shoulder_width = math.dist(L_SHOULDER[:2], R_SHOULDER[:2])
        flare_thresh = shoulder_width * 0.35 if shoulder_width > 0 else 80
        left_dx = abs(L_SHOULDER[0] - L_ELBOW[0])
        right_dx = abs(R_SHOULDER[0] - R_ELBOW[0])
        if left_dx > flare_thresh or right_dx > flare_thresh:
            feedback.append("Keep elbows close to your body")
            score -= 10

        if not feedback:
            feedback.append("Bicep curl form looks good")

        return {"valid": True, "elbow_angle": elbow_angle, "score": max(0, score), "feedback": feedback, "reps": rep_count, "stage": rep_stage}

    def analyze_pushup(self, landmarks: Optional[List[Tuple[float, float, float, float]]], timestamp: float) -> Dict:
        """Analyze push-up using elbow angle and body alignment.

        Requires a side-on camera angle for accurate body alignment measurement.
        Uses landmarks: shoulders (11,12), hips (23,24), knees (25,26), elbows (13,14)
        """
        if not landmarks:
            return {"valid": False, "feedback": ["No pose detected"]}

        try:
            L_SHOULDER = landmarks[11]
            R_SHOULDER = landmarks[12]
            L_HIP = landmarks[23]
            R_HIP = landmarks[24]
            L_KNEE = landmarks[25]
            R_KNEE = landmarks[26]
            L_ELBOW = landmarks[13]
            R_ELBOW = landmarks[14]
            L_WRIST = landmarks[15]
            R_WRIST = landmarks[16]
        except Exception:
            return {"valid": False, "feedback": ["Incomplete landmarks"]}

        # Check visibility
        if any(lm[3] < 0.5 for lm in [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]):
            return {"valid": False, "feedback": ["Low visibility of key joints"]}

        # Evaluate both sides and average
        left_body_angle = angle_between_points(L_SHOULDER[:2], L_HIP[:2], L_KNEE[:2])
        right_body_angle = angle_between_points(R_SHOULDER[:2], R_HIP[:2], R_KNEE[:2])
        body_alignment_angle = (left_body_angle + right_body_angle) / 2.0

        left_elbow_angle = angle_between_points(L_SHOULDER[:2], L_ELBOW[:2], L_WRIST[:2])
        right_elbow_angle = angle_between_points(R_SHOULDER[:2], R_ELBOW[:2], R_WRIST[:2])
        elbow_angle = (left_elbow_angle + right_elbow_angle) / 2.0

        # Smoothing: average push-up elbow angle over a shorter window to reduce lag
        hist = self.angle_history['pushup']
        hist.append(elbow_angle)
        smoothed_pushup_elbow = float(sum(hist) / len(hist))

        # Update rep counting for push-up: use more forgiving thresholds (arms may not fully lock)
        # top_thresh ~140-145 (arms extended but not locked), bottom_thresh ~100-110 (chest near ground)
        rep_count, rep_stage = self._update_reps('pushup', smoothed_pushup_elbow, top_thresh=144.0, bottom_thresh=105.0, timestamp=timestamp, min_interval=0.5)

        feedback = []
        score = 100

        # Ideal body alignment near a straight line: body_alignment_angle around 180
        if body_alignment_angle < 160:
            feedback.append("Hips sagging: keep a straight line (needs side camera)")
            score -= 25

        # Debug: print raw and smoothed elbow angles to observe values during pushups
        if self.debug_pushup:
            print(f"[PUSHUP DEBUG] raw_elbow={elbow_angle:.1f} smoothed_elbow={smoothed_pushup_elbow:.1f} reps={rep_count} stage={rep_stage}")

        # Elbow angle at bottom in side-view will be lower (more acute) than at top.
        # If raw elbow angle is large (>130) the user is not lowering enough.
        if elbow_angle > 130:
            feedback.append("Don't lower enough: bend elbows more")
            score -= 20
        # If elbow angle is very small (<85) this may indicate too deep / hyperflexion for some styles
        elif elbow_angle < 85:
            feedback.append("Avoid hyperflexing the elbows")
            score -= 10

        if not feedback:
            feedback.append("Push-up form looks good")

        return {"valid": True, "body_alignment_angle": body_alignment_angle, "elbow_angle": elbow_angle, "score": max(0, score), "feedback": feedback, "reps": rep_count, "stage": rep_stage}
