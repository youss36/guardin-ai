"""Automatic Brake System prototype using YOLO object detection.

This script simulates a smart car safety feature:
- Opens the webcam
- Detects road objects using YOLO
- Estimates danger using object type, position, and bounding-box size
- Activates an automatic brake alert when a dangerous object is too close
- Speaks alerts using pyttsx3

Notes:
- This is a hackathon-ready prototype, not a real vehicle control system.
- Distance is approximated from bounding-box size on the image.
- On first run, Ultralytics may download `yolov8n.pt` automatically.
"""

from __future__ import annotations

import threading
import time

import cv2
import pyttsx3
from ultralytics import YOLO


CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

CONFIDENCE_THRESHOLD = 0.45
BRAKE_FRAME_THRESHOLD = 3

# Approximate closeness thresholds using bounding-box area ratio.
HIGH_RISK_AREA_RATIO = 0.16
MEDIUM_RISK_AREA_RATIO = 0.08

# Objects that matter most for forward collision warnings.
DANGEROUS_LABELS = {
    "person",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
}

COLOR_GREEN = (0, 200, 0)
COLOR_RED = (0, 0, 255)
COLOR_ORANGE = (0, 165, 255)
COLOR_WHITE = (255, 255, 255)


class VoiceAlert:
    """Simple non-blocking voice alert helper."""

    def __init__(self, cooldown_seconds: float = 3.0) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.last_spoken = 0.0
        self.lock = threading.Lock()

    def speak(self, message: str) -> None:
        """Speak an alert message if cooldown has passed."""
        with self.lock:
            now = time.time()
            if now - self.last_spoken < self.cooldown_seconds:
                return
            self.last_spoken = now

        threading.Thread(target=self._run_tts, args=(message,), daemon=True).start()

    @staticmethod
    def _run_tts(message: str) -> None:
        """Run text-to-speech in a background thread."""
        try:
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except Exception:
            pass


def update_fps(previous_time: float) -> tuple[float, float]:
    """Return current FPS and updated timestamp."""
    current_time = time.time()
    elapsed = current_time - previous_time
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return fps, current_time


def object_is_in_driving_path(x1: int, x2: int, frame_width: int) -> bool:
    """Check if the object is near the center of the road view."""
    object_center_x = (x1 + x2) / 2
    road_center_x = frame_width / 2
    tolerance = frame_width * 0.22
    return abs(object_center_x - road_center_x) <= tolerance


def analyze_detection(label: str, x1: int, y1: int, x2: int, y2: int, frame_width: int, frame_height: int) -> tuple[str | None, float]:
    """Convert one object detection into a simple risk level.

    Returns:
    - risk label: None / "moderate" / "high"
    - area ratio for display
    """
    if label not in DANGEROUS_LABELS:
        return None, 0.0

    box_width = max(0, x2 - x1)
    box_height = max(0, y2 - y1)
    box_area = box_width * box_height
    frame_area = frame_width * frame_height
    area_ratio = box_area / frame_area

    if not object_is_in_driving_path(x1, x2, frame_width):
        return None, area_ratio

    if area_ratio >= HIGH_RISK_AREA_RATIO:
        return "high", area_ratio
    if area_ratio >= MEDIUM_RISK_AREA_RATIO:
        return "moderate", area_ratio
    return None, area_ratio


def main() -> None:
    """Run the automatic brake prototype."""
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Unable to access the webcam. Please check camera permissions.")

    voice_alert = VoiceAlert(cooldown_seconds=3.0)
    brake_frames = 0
    previous_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Warning: failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        frame_height, frame_width = frame.shape[:2]

        results = model(frame, verbose=False)[0]
        top_status = "Safe"
        top_color = COLOR_GREEN
        max_area_ratio = 0.0
        high_risk_found = False
        moderate_risk_found = False

        for box in results.boxes:
            confidence = float(box.conf[0])
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            class_id = int(box.cls[0])
            label = model.names[class_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            risk_level, area_ratio = analyze_detection(label, x1, y1, x2, y2, frame_width, frame_height)
            max_area_ratio = max(max_area_ratio, area_ratio)

            color = COLOR_GREEN
            if risk_level == "moderate":
                color = COLOR_ORANGE
                moderate_risk_found = True
            elif risk_level == "high":
                color = COLOR_RED
                high_risk_found = True

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )

        if high_risk_found:
            brake_frames += 1
        else:
            brake_frames = 0

        if brake_frames >= BRAKE_FRAME_THRESHOLD:
            top_status = "AUTOMATIC BRAKE ACTIVATED"
            top_color = COLOR_RED
            voice_alert.speak("Automatic brake activated. Danger ahead.")
        elif moderate_risk_found:
            top_status = "SLOW DOWN - OBJECT AHEAD"
            top_color = COLOR_ORANGE
            voice_alert.speak("Warning. Slow down. Object ahead.")

        fps, previous_time = update_fps(previous_time)

        cv2.putText(
            frame,
            f"Status: {top_status}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            top_color,
            2,
        )
        cv2.putText(
            frame,
            f"Brake Frames: {brake_frames}/{BRAKE_FRAME_THRESHOLD}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"Closest Object Ratio: {max_area_ratio:.3f}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            COLOR_WHITE,
            2,
        )

        # Draw the center driving path area for the demo.
        center_margin = int(frame_width * 0.22)
        center_x = frame_width // 2
        cv2.line(frame, (center_x - center_margin, 0), (center_x - center_margin, frame_height), COLOR_WHITE, 1)
        cv2.line(frame, (center_x + center_margin, 0), (center_x + center_margin, frame_height), COLOR_WHITE, 1)

        cv2.imshow("Automatic Brake System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
