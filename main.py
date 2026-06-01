"""main.py
Real-time demo integrating `PoseDetector` and `FormAnalyzer`.

Run this script to open the webcam, detect poses, analyze basic form,
and overlay feedback on the video stream.
"""
import serial
import sys
import time
from typing import Optional, List, Tuple
from collections import deque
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

def render_hud(
    annotated: cv2.Mat,
    selected_ex: int,
    reps_count: int,
    stage_str: Optional[str],
    feedback_items: List[Tuple[str, Tuple[int, int, int]]],
    fps: float,
    rep_display_start: float,
    REP_DISPLAY_DURATION: float
) -> None:
    """Renders the HUD over the annotated frame."""
    exercise_map = {1: 'Squat', 2: 'Bicep Curl', 3: 'Push-up'}
    
    # draw header box with colored stage
    overlay = annotated.copy()
    header_scale = 0.8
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

    left_x = header_tl[0] + 8
    left_y = header_tl[1] + h_text + 4
    cv2.putText(annotated, left_text, (left_x, left_y), cv2.FONT_HERSHEY_SIMPLEX, header_scale, (255, 255, 0), 2)

    right_x = left_x + w_left + 12
    cv2.putText(annotated, right_prefix, (right_x, left_y), cv2.FONT_HERSHEY_SIMPLEX, header_scale, (255, 255, 255), 2)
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

    # "REP +1!" animation
    if rep_display_start > 0 and (time.time() - rep_display_start) <= REP_DISPLAY_DURATION:
        elapsed = time.time() - rep_display_start
        alpha = 1.0 - (elapsed / REP_DISPLAY_DURATION)
        text = "REP +1!"
        txt_scale = 1.4
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, txt_scale, 4)
        cx = annotated.shape[1] // 2
        cy = int(annotated.shape[0] * 0.45)
        text_org = (cx - tw // 2, cy + th // 2)
        overlay = annotated.copy()
        pad_x = 20
        pad_y = 16
        tl = (text_org[0] - pad_x, text_org[1] - th - pad_y)
        br = (text_org[0] + tw + pad_x, text_org[1] + pad_y)
        cv2.rectangle(overlay, tl, br, (0, 0, 0), -1)
        cv2.putText(overlay, text, text_org, cv2.FONT_HERSHEY_SIMPLEX, txt_scale, (0, 255, 0), 4)
        cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0, annotated)

    # FPS overlay
    fps_text = f"FPS: {fps:.1f}"
    fps_scale = 0.6
    (wf, hf), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, fps_scale, 2)
    fps_tl = (10, 44)
    fps_br = (10 + wf + 12, 44 + hf + 8)
    overlay = annotated.copy()
    cv2.rectangle(overlay, fps_tl, fps_br, (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)
    cv2.putText(annotated, fps_text, (fps_tl[0] + 6, fps_tl[1] + hf + 2), cv2.FONT_HERSHEY_SIMPLEX, fps_scale, (255, 255, 0), 2)


def main(camera_index: int = 0):
    try:
        detector = PoseDetector(static_image_mode=False)
    except Exception as e:
        print(f"Failed to initialize PoseDetector: {e}")
        sys.exit(1)

    analyzer = FormAnalyzer()
    arduino = None
    try:
        arduino = serial.Serial("COM5",9600,timeout=1)
        time.sleep(2)
        arduino.reset_input_buffer()
        arduino.reset_output_buffer()
        print("Connected to Arduino")
    except Exception as e:
        print(f"Could not connect to Arduino: {e}")
        

    cap = cv2.VideoCapture(camera_index)
    window_name = 'Gym Form Trainer (press q to quit)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    view_mode = 0

    def _get_screen_size():
        import platform
        if platform.system() != "Windows":
            print("Warning: _get_screen_size() uses ctypes and may not work correctly on non-Windows platforms.")
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            return 1920, 1080

    def set_view_mode(mode: int):
        try:
            if mode == 0:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 1280, 720)
            elif mode == 1:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                sw, sh = _get_screen_size()
                cv2.resizeWindow(window_name, sw, sh)
            elif mode == 2:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except Exception:
            pass

    set_view_mode(view_mode)
    if not cap.isOpened():
        print("Cannot open camera")
        detector.close()
        sys.exit(1)

    last_frame_time: Optional[float] = None
    fps_history = deque(maxlen=10)
    
    selected_ex = 1
    previous_reps = {1: 0, 2: 0, 3: 0}
    rep_display_start = {1: 0.0, 2: 0.0, 3: 0.0}
    REP_DISPLAY_DURATION = 0.5
    exercise_map = {1: 'Squat', 2: 'Bicep Curl', 3: 'Push-up'}
    last_score_category = None
    last_score_send_time = 0.0
    SCORE_SEND_INTERVAL = 0.5
    last_oled_send_time = 0.0
    OLED_SEND_INTERVAL = 0.5

    def handle_keypress(key: int, current_ex: int) -> int:
        nonlocal view_mode
        if key == ord('1') and current_ex != 1:
            previous_reps[1] = analyzer.rep_state['squat']['count']
            rep_display_start[1] = 0.0
            return 1
        elif key == ord('2') and current_ex != 2:
            previous_reps[2] = analyzer.rep_state['bicep_curl']['count']
            rep_display_start[2] = 0.0
            return 2
        elif key == ord('3') and current_ex != 3:
            previous_reps[3] = analyzer.rep_state['pushup']['count']
            rep_display_start[3] = 0.0
            return 3
        elif key == ord('f'):
            try:
                view_mode = (view_mode + 1) % 3
                set_view_mode(view_mode)
            except Exception:
                pass
        return current_ex

    def switch_to_next_exercise(current_ex: int) -> int:
        next_ex = current_ex + 1

        if next_ex > 3:
            next_ex = 1

        if next_ex == 1:
            previous_reps[1] = analyzer.rep_state['squat']['count']
            rep_display_start[1] = 0.0
        elif next_ex == 2:
            previous_reps[2] = analyzer.rep_state['bicep_curl']['count']
            rep_display_start[2] = 0.0
        elif next_ex == 3:
            previous_reps[3] = analyzer.rep_state['pushup']['count']
            rep_display_start[3] = 0.0

        print(f"Switched to {exercise_map[next_ex]}")
        return next_ex

    def read_arduino_button(current_ex: int) -> int:
        if arduino is None:
            return current_ex
        try:
            while arduino.in_waiting > 0:
                line = arduino.readline().decode(errors="ignore").strip()
                if line == "BTN:NEXT":
                    return switch_to_next_exercise(current_ex)
        except Exception as e:
            print(f"Failed to read from Arduino: {e}")
        return current_ex


    def get_score_category(score : int) -> str:
        if score >= 90:
            return "GOOD"
        elif score >= 70:
            return "OKAY"
        else:
            return "BAD"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            now = time.time()
            if last_frame_time is not None:
                fps_history.append(1.0 / (now - last_frame_time) if now != last_frame_time else 0.0)
            last_frame_time = now
            avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0.0

            annotated, landmarks = detector.process_frame(frame)

            feedback_items: List[Tuple[str, Tuple[int, int, int]]] = []
            reps_count = 0
            stage_str = None
            if landmarks is None:
                feedback_items.append(("No person detected", (0, 0, 255)))
            else:
                if selected_ex == 1:
                    result = analyzer.analyze_squat(landmarks, now)
                elif selected_ex == 2:
                    result = analyzer.analyze_bicep_curl(landmarks, now)
                elif selected_ex == 3:
                    result = analyzer.analyze_pushup(landmarks, now)
                
                score = int(result.get('score',0))
                color = score_to_color(score)
                score_category = get_score_category(score)
                if arduino is not None:
                    try:
                        if score_category != last_score_category or (now - last_score_send_time) >= SCORE_SEND_INTERVAL:
                            arduino.write(f"SCORE:{score}\n".encode())
                            last_score_category = score_category
                            last_score_send_time = now
                    except Exception as e:
                        print(f"Failed to send score to Arduino: {e}")
                        arduino = None

                if result.get('valid'):
                    feedback_items.append((f"{exercise_map[selected_ex]}: {score} - {result['feedback'][0]}", color))
                else:
                    feedback_items.append((result['feedback'][0], color))
                
                reps_count = int(result.get('reps', 0))
                stage_str = result.get('stage')
                feedback_text = result['feedback'][0]
                if arduino is not None and (now - last_oled_send_time) >= OLED_SEND_INTERVAL:
                    try:
                        exercise_name = exercise_map[selected_ex]
                        clean_feedback = feedback_text.replace("|","/")
                        clean_feedback = clean_feedback[:22]
                        oled_message = f"OLED:{exercise_name}|{reps_count}|{score}|{clean_feedback}\n"
                        arduino.write(oled_message.encode())
                        last_oled_send_time = now
                    except Exception as e:
                        print(f"Failed to send oled to Arduino: {e}")
                        arduino = None

            # Check for rep increase
            prev = previous_reps.get(selected_ex, 0)
            if reps_count > prev:
                rep_display_start[selected_ex] = now
                previous_reps[selected_ex] = reps_count
                print(f"REP COUNTED: {reps_count} - sending BEEP to Arduino")

                if arduino is not None:
                    try:
                        arduino.write(b"BEEP\n")
                        arduino.flush()
                    except Exception as e:
                        print(f"Failed to send beep to Arduino: {e}")
                        arduino = None
            else:
                previous_reps[selected_ex] = reps_count

            # Clear expired display timestamps
            if rep_display_start[selected_ex] > 0 and (now - rep_display_start[selected_ex]) > REP_DISPLAY_DURATION:
                rep_display_start[selected_ex] = 0.0

            render_hud(
                annotated,
                selected_ex,
                reps_count,
                stage_str,
                feedback_items,
                avg_fps,
                rep_display_start[selected_ex],
                REP_DISPLAY_DURATION
            )

            cv2.imshow(window_name, annotated)
            selected_ex = read_arduino_button(selected_ex)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            selected_ex = handle_keypress(key, selected_ex)

    finally:
        cap.release()
        detector.close()
        if arduino is not None:
            arduino.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
