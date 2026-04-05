"""Real-time camera alert system for drowsiness and hand/phone distraction.

This file is intentionally independent from the earlier experiments.
It uses only OpenCV plus pyttsx3 so it can run in the current project.

Features:
- Opens the webcam
- Detects the face
- Detects eyes inside the face
- Sends an alert if eyes stay closed / not detected for several frames
- Sends an alert if a hand-like skin region appears near the face
- Plays a voice alert using pyttsx3

Notes:
- The eye alert is more reliable than the hand/phone alert.
- The hand/phone detection is a practical heuristic:
  it looks for a skin-colored hand region near the face, which often happens
  when someone holds a phone near the ear or blocks part of the face.
- Press q to quit.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pyttsx3


# Camera and detection settings
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# Alert thresholds
DROWSY_FRAME_THRESHOLD = 3
NO_FACE_FRAME_THRESHOLD = 25
HAND_NEAR_FACE_THRESHOLD = 8
MIN_EYES_FOR_AWAKE = 2

# Colors in BGR format
COLOR_GREEN = (0, 200, 0)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_CYAN = (255, 255, 0)
COLOR_ORANGE = (0, 165, 255)


class VoiceAlert:
    """Simple non-blocking text-to-speech helper with cooldown."""

    def __init__(self, cooldown_seconds: float = 3.0) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.last_spoken_at = 0.0
        self.lock = threading.Lock()

    def speak(self, message: str) -> None:
        """Speak the message if enough time passed since the last alert."""
        with self.lock:
            now = time.time()
            if now - self.last_spoken_at < self.cooldown_seconds:
                return
            self.last_spoken_at = now

        thread = threading.Thread(target=self._run_tts, args=(message,), daemon=True)
        thread.start()

    @staticmethod
    def _run_tts(message: str) -> None:
        """Run pyttsx3 in a background thread."""
        try:
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except Exception:
            # If text-to-speech fails, the visual alert still works.
            pass


def update_fps(previous_time: float) -> tuple[float, float]:
    """Return current FPS and the refreshed timestamp."""
    current_time = time.time()
    elapsed = current_time - previous_time
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return fps, current_time


def create_skin_mask(frame: np.ndarray) -> np.ndarray:
    """Create a basic skin mask using HSV and YCrCb color spaces."""
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)

    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)

    # HSV skin range
    hsv_mask = cv2.inRange(hsv, np.array([0, 25, 40]), np.array([25, 180, 255]))

    # YCrCb skin range
    ycrcb_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))

    skin_mask = cv2.bitwise_and(hsv_mask, ycrcb_mask)
    kernel = np.ones((5, 5), np.uint8)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    return skin_mask


def detect_hand_near_face(frame: np.ndarray, face_box: tuple[int, int, int, int] | None) -> tuple[bool, tuple[int, int, int, int] | None]:
    """Detect a hand-like skin region near the face.

    This is a heuristic for situations like holding a phone near the face.
    """
    if face_box is None:
        return False, None

    x, y, w, h = face_box
    frame_h, frame_w = frame.shape[:2]

    # Build a region around the face where a raised hand / phone usually appears.
    zone_x1 = max(0, x - int(0.8 * w))
    zone_y1 = max(0, y - int(0.1 * h))
    zone_x2 = min(frame_w, x + w + int(0.8 * w))
    zone_y2 = min(frame_h, y + h + int(0.6 * h))

    if zone_x2 <= zone_x1 or zone_y2 <= zone_y1:
        return False, None

    zone = frame[zone_y1:zone_y2, zone_x1:zone_x2].copy()
    skin_mask = create_skin_mask(zone)

    # Remove the face area itself from the mask so the face is not mistaken for a hand.
    face_local_x1 = x - zone_x1
    face_local_y1 = y - zone_y1
    face_local_x2 = face_local_x1 + w
    face_local_y2 = face_local_y1 + h
    cv2.rectangle(
        skin_mask,
        (face_local_x1, face_local_y1),
        (face_local_x2, face_local_y2),
        0,
        -1,
    )

    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1800:
            continue

        rx, ry, rw, rh = cv2.boundingRect(contour)
        global_box = (zone_x1 + rx, zone_y1 + ry, rw, rh)
        return True, global_box

    return False, None


def main() -> None:
    """Run the real-time alert system."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    left_eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_lefteye_2splits.xml"
    )
    right_eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_righteye_2splits.xml"
    )
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Unable to access the webcam. Please check camera permissions.")

    voice_alert = VoiceAlert(cooldown_seconds=3.5)
    drowsy_frames = 0
    no_face_frames = 0
    hand_frames = 0
    previous_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Warning: failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(120, 120),
        )

        status_lines: list[tuple[str, tuple[int, int, int]]] = []
        eye_count = 0
        face_box = None
        hand_box = None

        if len(faces) == 0:
            no_face_frames += 1
            drowsy_frames = 0
            hand_frames = 0
            status_lines.append(("Searching face", COLOR_WHITE))
        else:
            no_face_frames = 0
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            face_box = (x, y, w, h)
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_GREEN, 2)

            roi_height = int(h * 0.6)
            roi_gray = gray[y : y + roi_height, x : x + w]
            roi_color = frame[y : y + roi_height, x : x + w]

            left_half_gray = roi_gray[:, : w // 2]
            right_half_gray = roi_gray[:, w // 2 :]

            left_eyes = left_eye_cascade.detectMultiScale(
                left_half_gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(18, 18),
            )
            right_eyes = right_eye_cascade.detectMultiScale(
                right_half_gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(18, 18),
            )

            detected_eyes = []

            if len(left_eyes) > 0:
                lex, ley, lew, leh = max(left_eyes, key=lambda box: box[2] * box[3])
                detected_eyes.append((lex, ley, lew, leh))

            if len(right_eyes) > 0:
                rex, rey, rew, reh = max(right_eyes, key=lambda box: box[2] * box[3])
                detected_eyes.append((rex + (w // 2), rey, rew, reh))

            # Fallback detector to improve eye tracking when the split cascades miss one eye.
            generic_eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(18, 18),
            )
            for ex, ey, ew, eh in generic_eyes:
                if ey > int(roi_height * 0.55):
                    continue

                is_far_from_existing = True
                for dx, dy, dw, dh in detected_eyes:
                    center_distance = abs((ex + ew // 2) - (dx + dw // 2))
                    if center_distance < 25:
                        is_far_from_existing = False
                        break

                if is_far_from_existing:
                    detected_eyes.append((ex, ey, ew, eh))

            detected_eyes = sorted(detected_eyes, key=lambda box: box[0])[:2]

            eye_count = len(detected_eyes)

            for ex, ey, ew, eh in detected_eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), COLOR_CYAN, 2)

            if eye_count >= MIN_EYES_FOR_AWAKE:
                drowsy_frames = 0
                status_lines.append(("Awake", COLOR_GREEN))
            else:
                drowsy_frames += 1
                status_lines.append(("Eyes closed / not clear", COLOR_WHITE))

                if drowsy_frames >= DROWSY_FRAME_THRESHOLD:
                    status_lines = [("DROWSY ALERT!", COLOR_RED)]
                    voice_alert.speak("Drowsy alert. Please wake up.")

            hand_detected, hand_box = detect_hand_near_face(frame, face_box)
            if hand_detected:
                hand_frames += 1
            else:
                hand_frames = 0

            if hand_box is not None:
                hx, hy, hw, hh = hand_box
                cv2.rectangle(frame, (hx, hy), (hx + hw, hy + hh), COLOR_ORANGE, 2)

            if hand_frames >= HAND_NEAR_FACE_THRESHOLD:
                status_lines.append(("HAND / PHONE ALERT!", COLOR_ORANGE))
                voice_alert.speak("Phone or hand distraction detected.")

        if no_face_frames >= NO_FACE_FRAME_THRESHOLD:
            status_lines = [("FACE NOT VISIBLE", COLOR_RED)]
            voice_alert.speak("Driver face is not visible.")

        fps, previous_time = update_fps(previous_time)

        y_text = 40
        for text, color in status_lines:
            cv2.putText(
                frame,
                f"Status: {text}",
                (20, y_text),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                color,
                2,
            )
            y_text += 35

        cv2.putText(
            frame,
            f"Eyes Detected: {eye_count}",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"Drowsy Frames: {drowsy_frames}/{DROWSY_FRAME_THRESHOLD}",
            (20, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"Hand Frames: {hand_frames}/{HAND_NEAR_FACE_THRESHOLD}",
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"No Face Frames: {no_face_frames}/{NO_FACE_FRAME_THRESHOLD}",
            (20, 255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 290),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )

        cv2.imshow("Smart Camera Alert System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
