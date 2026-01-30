"""main.py
Real-time demo integrating `PoseDetector` and `FormAnalyzer`.

Run this script to open the webcam, detect poses, analyze basic form,
and overlay feedback on the video stream.
"""
import sys
import time
from typing import Optional, List, Tuple
import cv2

from pose_detector import PoseDetector
from form_analyzer import FormAnalyzer


def score_to_color(score: int) -> Tuple[int, int, int]:
    """Map score to BGR color: green/yellow/red."""
    if score >= 90:
        return (0, 255, 0)
    if score >= 70:
        return (0, 255, 255)
    return (0, 0, 255)


def stage_to_color(stage: str) -> Tuple[int, int, int]:
    """Map stage string to BGR color: top->green, bottom->yellow, default white."""
    if not stage:
        return (255, 255, 255)
    s = stage.lower()
    if s == 'top':
        return (0, 255, 0)
    if s == 'bottom':
        return (0, 255, 255)
    return (255, 255, 255)


def draw_feedback(frame, feedback_items: List[Tuple[str, Tuple[int, int, int]]], origin=(10, 80), line_height=28, scale=0.6):
    """Draw feedback lines with semi-transparent background.

    `feedback_items` is a list of (text, color) where color is BGR tuple.
    """
    overlay = frame.copy()
    x, y = origin
    padding_x = 8
    padding_y = 6
    for i, (text, color) in enumerate(feedback_items):
        text_pos = (x, y + i * line_height)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        rect_tl = (text_pos[0] - padding_x, text_pos[1] - h - padding_y)
        rect_br = (text_pos[0] + w + padding_x, text_pos[1] + padding_y)
        # draw filled rect on overlay
        cv2.rectangle(overlay, rect_tl, rect_br, (0, 0, 0), -1)
        # blend
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        # draw text
        cv2.putText(frame, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main(camera_index: int = 0):
    try:
        detector = PoseDetector(static_image_mode=False)
    except Exception as e:
        print(f"Failed to initialize PoseDetector: {e}")
        sys.exit(1)

    analyzer = FormAnalyzer()

    cap = cv2.VideoCapture(camera_index)
    # create a resizable named window (will be used with view mode toggle)
    window_name = 'Gym Form Trainer (press q to quit)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # view modes: 0 = windowed (1280x720), 1 = windowed-fullscreen (resize to screen),
    # 2 = true fullscreen (OS fullscreen via OpenCV)
    view_mode = 0

    def _get_screen_size():
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            return 1920, 1080

    def set_view_mode(mode: int):
        try:
            if mode == 0:
                # normal windowed
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 1280, 720)
            elif mode == 1:
                # windowed fullscreen (resize to screen resolution, not OS fullscreen)
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                sw, sh = _get_screen_size()
                cv2.resizeWindow(window_name, sw, sh)
            elif mode == 2:
                # true fullscreen (may be platform/window-manager dependent)
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except Exception:
            pass

    # apply initial view
    set_view_mode(view_mode)
    if not cap.isOpened():
        print("Cannot open camera")
        detector.close()
        sys.exit(1)

    last_frame_time: Optional[float] = None
    # per-exercise previous rep counts to detect increases
    previous_reps = {1: 0, 2: 0, 3: 0}
    # per-exercise rep display timestamps for showing "REP +1!"
    rep_display_start = {1: 0.0, 2: 0.0, 3: 0.0}
    REP_DISPLAY_DURATION = 0.5

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            annotated, landmarks = detector.process_frame(frame)

            # Exercise selection: 1=Squat, 2=Bicep Curl, 3=Push-up
            exercise_map = {1: 'Squat', 2: 'Bicep Curl', 3: 'Push-up'}
            # store selected exercise outside loop if changed via keypress
            if 'selected_ex' not in locals():
                selected_ex = 1

            feedback_items: List[Tuple[str, Tuple[int, int, int]]] = []
            reps_count = 0
            stage_str = None
            if landmarks is None:
                feedback_items.append(("No person detected", (0, 0, 255)))
            else:
                if selected_ex == 1:
                    result = analyzer.analyze_squat(landmarks)
                    score = int(result.get('score', 0))
                    color = score_to_color(score)
                    feedback_items.append((f"{exercise_map[1]}: {score} - {result['feedback'][0]}", color))
                    reps_count = int(result.get('reps', 0))
                    stage_str = result.get('stage')
                elif selected_ex == 2:
                    result = analyzer.analyze_bicep_curl(landmarks)
                    score = int(result.get('score', 0))
                    color = score_to_color(score)
                    feedback_items.append((f"{exercise_map[2]}: {score} - {result['feedback'][0]}", color))
                    reps_count = int(result.get('reps', 0))
                    stage_str = result.get('stage')
                elif selected_ex == 3:
                    result = analyzer.analyze_pushup(landmarks)
                    score = int(result.get('score', 0))
                    color = score_to_color(score)
                    feedback_items.append((f"{exercise_map[3]}: {score} - {result['feedback'][0]}", color))
                    reps_count = int(result.get('reps', 0))
                    stage_str = result.get('stage')

            # Draw current exercise and controls with semi-transparent backgrounds
            header_text = f"Exercise: {exercise_map.get(selected_ex,'Unknown')}  Reps: {reps_count}"

            # draw header box with colored stage
            overlay = annotated.copy()
            header_scale = 0.8
            # split header into left (exercise) and right (reps/stage) to color stage
            left_text = f"Exercise: {exercise_map.get(selected_ex,'Unknown')}"
            right_prefix = f"Reps: {reps_count} | Stage: "
            stage_text = stage_str if stage_str is not None else 'N/A'

            (w_left, h_text), _ = cv2.getTextSize(left_text, cv2.FONT_HERSHEY_SIMPLEX, header_scale, 2)
            (w_right, _), _ = cv2.getTextSize(right_prefix + stage_text, cv2.FONT_HERSHEY_SIMPLEX, header_scale, 2)
            padding = 16
            header_tl = (10, 10)
            header_br = (10 + w_left + 20 + w_right + padding, 10 + h_text + 12)
            cv2.rectangle(overlay, header_tl, header_br, (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)

            # draw left text
            left_x = header_tl[0] + 8
            left_y = header_tl[1] + h_text + 4
            cv2.putText(annotated, left_text, (left_x, left_y), cv2.FONT_HERSHEY_SIMPLEX, header_scale, (255, 255, 0), 2)

            # draw right prefix and colored stage
            right_x = left_x + w_left + 12
            cv2.putText(annotated, right_prefix, (right_x, left_y), cv2.FONT_HERSHEY_SIMPLEX, header_scale, (255, 255, 255), 2)
            # draw stage with color
            stage_col = stage_to_color(stage_text)
            (w_pref, _), _ = cv2.getTextSize(right_prefix, cv2.FONT_HERSHEY_SIMPLEX, header_scale, 2)
            stage_x = right_x + w_pref
            cv2.putText(annotated, stage_text, (stage_x, left_y), cv2.FONT_HERSHEY_SIMPLEX, header_scale, stage_col, 2)

            # draw controls at bottom
            controls = "Press 1:Squat 2:Curl 3:Push-up f:Change view | q:Quit"
            controls_scale = 0.5
            (wc, hc), _ = cv2.getTextSize(controls, cv2.FONT_HERSHEY_SIMPLEX, controls_scale, 1)
            h_img = annotated.shape[0]
            ctl_tl = (10, h_img - hc - 20)
            ctl_br = (10 + wc + 12, h_img - 8)
            overlay = annotated.copy()
            cv2.rectangle(overlay, ctl_tl, ctl_br, (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)
            cv2.putText(annotated, controls, (ctl_tl[0] + 6, ctl_tl[1] + hc + 2), cv2.FONT_HERSHEY_SIMPLEX, controls_scale, (200, 200, 200), 1)

            # Draw feedback items
            draw_feedback(annotated, feedback_items, origin=(10, 80), line_height=28, scale=0.6)

            # Check for rep increase and trigger center overlay
            try:
                prev = previous_reps.get(selected_ex, 0)
                if reps_count > prev:
                    rep_display_start[selected_ex] = time.time()
                    previous_reps[selected_ex] = reps_count
                else:
                    # update previous value in case of external reset
                    previous_reps[selected_ex] = reps_count
            except Exception:
                pass

            # If within display window, draw centered fading "REP +1!"
            start_t = rep_display_start.get(selected_ex, 0.0)
            if start_t and (time.time() - start_t) <= REP_DISPLAY_DURATION:
                elapsed = time.time() - start_t
                alpha = 1.0 - (elapsed / REP_DISPLAY_DURATION)
                text = "REP +1!"
                txt_scale = 1.4
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, txt_scale, 4)
                cx = annotated.shape[1] // 2
                cy = int(annotated.shape[0] * 0.45)
                text_org = (cx - tw // 2, cy + th // 2)
                overlay = annotated.copy()
                # background rounded rectangle-like box
                pad_x = 20
                pad_y = 16
                tl = (text_org[0] - pad_x, text_org[1] - th - pad_y)
                br = (text_org[0] + tw + pad_x, text_org[1] + pad_y)
                cv2.rectangle(overlay, tl, br, (0, 0, 0), -1)
                # draw text in green on overlay
                cv2.putText(overlay, text, text_org, cv2.FONT_HERSHEY_SIMPLEX, txt_scale, (0, 255, 0), 4)
                # blend with alpha (higher alpha earlier)
                cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0, annotated)
            else:
                # clear expired display timestamps
                if start_t and (time.time() - start_t) > REP_DISPLAY_DURATION:
                    rep_display_start[selected_ex] = 0.0

            # FPS overlay
            now = time.time()
            if last_frame_time is None:
                fps = 0.0
            else:
                fps = 1.0 / (now - last_frame_time) if now != last_frame_time else 0.0
            last_frame_time = now
            # draw FPS with semi-transparent background
            fps_text = f"FPS: {fps:.1f}"
            fps_scale = 0.6
            (wf, hf), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, fps_scale, 2)
            fps_tl = (10, 44)
            fps_br = (10 + wf + 12, 44 + hf + 8)
            overlay = annotated.copy()
            cv2.rectangle(overlay, fps_tl, fps_br, (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)
            cv2.putText(annotated, fps_text, (fps_tl[0] + 6, fps_tl[1] + hf + 2), cv2.FONT_HERSHEY_SIMPLEX, fps_scale, (255, 255, 0), 2)

            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('1'):
                selected_ex = 1
            elif key == ord('2'):
                selected_ex = 2
            elif key == ord('3'):
                selected_ex = 3
            elif key == ord('f'):
                # cycle view modes: 0 -> 1 -> 2 -> 0
                try:
                    view_mode = (view_mode + 1) % 3
                    set_view_mode(view_mode)
                except Exception:
                    pass

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
