"""Eye-based drowsiness alert using MediaPipe Face Mesh and EAR.

This file restores the original idea from the beginning:
- Webcam capture with OpenCV
- Face and eye landmarks with MediaPipe Face Mesh
- Eye Aspect Ratio (EAR)
- Drowsiness alert when EAR stays low for a few consecutive frames
- Voice alert with pyttsx3

Important:
- Run this file with the project virtual environment because it imports
  MediaPipe from `mediapipe.python.solutions`.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Iterable

import cv2
import numpy as np
import pyttsx3
from mediapipe.python.solutions import face_mesh as mp_face_mesh


# Eye landmark indices used for EAR.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Sensitivity values tuned to trigger faster than before.
EAR_THRESHOLD = 0.23
CONSECUTIVE_FRAMES = 4
SMOOTHING_WINDOW = 4

FRAME_WIDTH = 960
FRAME_HEIGHT = 540

COLOR_GREEN = (0, 200, 0)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_CYAN = (255, 255, 0)


class VoiceAlert:
    """Speak alerts without blocking the camera loop."""

    def __init__(self, cooldown_seconds: float = 3.0) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.last_spoken = 0.0
        self.lock = threading.Lock()

    def speak(self, message: str) -> None:
        """Speak the message if the cooldown has passed."""
        with self.lock:
            now = time.time()
            if now - self.last_spoken < self.cooldown_seconds:
                return
            self.last_spoken = now

        threading.Thread(target=self._run_tts, args=(message,), daemon=True).start()

    @staticmethod
    def _run_tts(message: str) -> None:
        """Run text-to-speech in the background."""
        try:
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except Exception:
            pass


def calculate_ear(eye_points: np.ndarray) -> float:
    """Compute Eye Aspect Ratio from 6 eye landmark points."""
    vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])

    if horizontal == 0:
        return 0.0

    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def extract_eye_points(
    landmarks: Iterable,
    image_width: int,
    image_height: int,
    indices: list[int],
) -> np.ndarray:
    """Convert normalized MediaPipe landmarks to pixel coordinates."""
    return np.array(
        [
            (
                int(landmarks[index].x * image_width),
                int(landmarks[index].y * image_height),
            )
            for index in indices
        ],
        dtype=np.float32,
    )


def draw_eye_landmarks(frame: np.ndarray, eye_points: np.ndarray) -> None:
    """Draw small points over the detected eye landmarks."""
    for x, y in eye_points.astype(int):
        cv2.circle(frame, (x, y), 2, COLOR_CYAN, -1)


def update_fps(previous_time: float) -> tuple[float, float]:
    """Return current FPS and the new time marker."""
    current_time = time.time()
    elapsed = current_time - previous_time
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return fps, current_time


def main() -> None:
    """Run the eye-based drowsiness detector."""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Unable to access the webcam.")

    ear_buffer = collections.deque(maxlen=SMOOTHING_WINDOW)
    drowsy_frames = 0
    previous_time = time.time()
    voice_alert = VoiceAlert(cooldown_seconds=3.0)

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            status_text = "Awake"
            status_color = COLOR_GREEN
            ear_value = 0.0

            if results.multi_face_landmarks:
                image_height, image_width = frame.shape[:2]
                face_landmarks = results.multi_face_landmarks[0].landmark

                left_eye = extract_eye_points(face_landmarks, image_width, image_height, LEFT_EYE)
                right_eye = extract_eye_points(face_landmarks, image_width, image_height, RIGHT_EYE)

                draw_eye_landmarks(frame, left_eye)
                draw_eye_landmarks(frame, right_eye)

                left_ear = calculate_ear(left_eye)
                right_ear = calculate_ear(right_eye)
                current_ear = (left_ear + right_ear) / 2.0

                ear_buffer.append(current_ear)
                ear_value = float(np.mean(ear_buffer))

                if ear_value < EAR_THRESHOLD:
                    drowsy_frames += 1
                else:
                    drowsy_frames = 0

                if drowsy_frames >= CONSECUTIVE_FRAMES:
                    status_text = "DROWSY ALERT!"
                    status_color = COLOR_RED
                    voice_alert.speak("Drowsy alert. Please wake up.")
            else:
                drowsy_frames = 0
                status_text = "Face Not Found"
                status_color = COLOR_RED

            fps, previous_time = update_fps(previous_time)

            cv2.putText(
                frame,
                f"EAR: {ear_value:.3f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                COLOR_WHITE,
                2,
            )
            cv2.putText(
                frame,
                f"Status: {status_text}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                status_color,
                2,
            )
            cv2.putText(
                frame,
                f"Drowsy Frames: {drowsy_frames}/{CONSECUTIVE_FRAMES}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                COLOR_WHITE,
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                COLOR_WHITE,
                2,
            )

            cv2.imshow("Eye EAR Alert System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
