"""Real-time driver monitoring using OpenCV face and eye detection.

This version is designed to work immediately with the current environment.
It does not rely on MediaPipe or a trained image classifier.

What it does:
- Detects the driver's face
- Detects eyes inside the face
- Classifies the state as Awake / Drowsy / Face Not Visible
- Shows FPS and counters on screen

Controls:
- Press q to quit
"""

from __future__ import annotations

import time

import cv2

from config import CAMERA_INDEX, COLOR_GREEN, COLOR_RED, COLOR_WHITE, FRAME_HEIGHT, FRAME_WIDTH

# Detection settings tuned to be practical for webcam usage.
DROWSY_CONSECUTIVE_FRAMES = 8
NO_FACE_CONSECUTIVE_FRAMES = 20
MIN_EYES_FOR_AWAKE = 1


def update_fps(previous_time: float) -> tuple[float, float]:
    """Return the current FPS and the updated time marker."""
    current_time = time.time()
    elapsed = current_time - previous_time
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return fps, current_time


def main() -> None:
    """Run the real-time monitoring loop."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    left_eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_lefteye_2splits.xml")
    right_eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_righteye_2splits.xml"
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Unable to access the webcam. Please check your camera permissions.")

    drowsy_frame_count = 0
    no_face_frame_count = 0
    previous_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            print("Warning: failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(120, 120),
        )

        eye_count = 0
        status_text = "Awake"
        status_color = COLOR_GREEN

        if len(faces) == 0:
            no_face_frame_count += 1
            drowsy_frame_count = 0

            if no_face_frame_count >= NO_FACE_CONSECUTIVE_FRAMES:
                status_text = "FACE NOT VISIBLE"
                status_color = COLOR_RED
            else:
                status_text = "Searching Face"
        else:
            no_face_frame_count = 0

            # Use the largest detected face.
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_GREEN, 2)

            # Focus on the upper part of the face where the eyes usually are.
            roi_height = int(h * 0.6)
            roi_gray = gray[y : y + roi_height, x : x + w]
            roi_color = frame[y : y + roi_height, x : x + w]

            left_half_gray = roi_gray[:, : w // 2]
            right_half_gray = roi_gray[:, w // 2 :]

            left_eyes = left_eye_cascade.detectMultiScale(
                left_half_gray,
                scaleFactor=1.05,
                minNeighbors=4,
                minSize=(20, 20),
            )
            right_eyes = right_eye_cascade.detectMultiScale(
                right_half_gray,
                scaleFactor=1.05,
                minNeighbors=4,
                minSize=(20, 20),
            )

            detected_eyes = []

            if len(left_eyes) > 0:
                lex, ley, lew, leh = max(left_eyes, key=lambda box: box[2] * box[3])
                detected_eyes.append((lex, ley, lew, leh))

            if len(right_eyes) > 0:
                rex, rey, rew, reh = max(right_eyes, key=lambda box: box[2] * box[3])
                detected_eyes.append((rex + (w // 2), rey, rew, reh))

            eye_count = len(detected_eyes)

            for ex, ey, ew, eh in detected_eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 2)

            if eye_count >= MIN_EYES_FOR_AWAKE:
                drowsy_frame_count = 0
                status_text = "Awake"
                status_color = COLOR_GREEN
            else:
                drowsy_frame_count += 1
                status_text = "Eyes Closed / Not Detected"
                status_color = COLOR_WHITE

                if drowsy_frame_count >= DROWSY_CONSECUTIVE_FRAMES:
                    status_text = "DROWSY ALERT!"
                    status_color = COLOR_RED

        fps, previous_time = update_fps(previous_time)

        cv2.putText(
            frame,
            f"Status: {status_text}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            status_color,
            2,
        )
        cv2.putText(
            frame,
            f"Eyes Detected: {eye_count}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"Drowsy Frames: {drowsy_frame_count}/{DROWSY_CONSECUTIVE_FRAMES}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"No Face Frames: {no_face_frame_count}/{NO_FACE_CONSECUTIVE_FRAMES}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )

        cv2.imshow("Driver Behavior Monitoring", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
