"""Real-time driver behavior monitoring using a trained image classifier."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

from config import (
    ALERT_CONSECUTIVE_FRAMES,
    CAMERA_INDEX,
    CLASSIFIER_MODEL_PATH,
    CLASS_LABELS_PATH,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_WHITE,
    DANGEROUS_CLASSES,
    DISTRACTED_CLASSES,
    DROWSY_CLASSES,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MIN_ALERT_CONFIDENCE,
    NO_FACE_ALERT_FRAMES,
    TRAIN_IMAGE_SIZE,
    create_prediction_buffer,
)


def update_fps(previous_time: float) -> tuple[float, float]:
    """Return current FPS and the refreshed timestamp."""
    current_time = time.time()
    elapsed = current_time - previous_time
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return fps, current_time


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Resize and prepare a frame for the classifier."""
    resized = cv2.resize(frame, TRAIN_IMAGE_SIZE)
    rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    batch = np.expand_dims(rgb_frame.astype(np.float32), axis=0)
    return tf.keras.applications.mobilenet_v2.preprocess_input(batch)


def load_labels() -> list[str]:
    """Load class labels saved during training."""
    labels_path = Path(CLASS_LABELS_PATH)
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Label file not found: {labels_path}. Run train_driver_state_model.py first."
        )

    with open(labels_path, "r", encoding="utf-8") as labels_file:
        return json.load(labels_file)


def map_status(predicted_label: str, confidence: float) -> tuple[str, tuple[int, int, int], bool]:
    """Map raw class labels into simpler demo-friendly statuses."""
    if confidence < MIN_ALERT_CONFIDENCE:
        return "Checking...", COLOR_WHITE, False

    if predicted_label in DROWSY_CLASSES:
        return "Drowsy", COLOR_RED, True

    if predicted_label in DISTRACTED_CLASSES:
        return "Distracted", COLOR_RED, True

    # The current model is over-predicting "closed" on webcam images,
    # so we surface it as uncertain instead of treating it as real drowsiness.
    if predicted_label == "closed":
        return "Uncertain (closed bias)", COLOR_WHITE, False

    return "Safe", COLOR_GREEN, False


def main() -> None:
    """Run real-time webcam inference using the trained classifier."""
    model_path = Path(CLASSIFIER_MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run train_driver_state_model.py first."
        )

    model = tf.keras.models.load_model(model_path)
    class_names = load_labels()
    prediction_buffer = create_prediction_buffer()
    danger_frame_count = 0
    no_face_frame_count = 0
    previous_time = time.time()
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Unable to access the webcam. Please check camera permissions.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Warning: failed to read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )

        main_face = None
        if len(faces) == 0:
            no_face_frame_count += 1
        else:
            no_face_frame_count = 0
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            main_face = (x, y, w, h)
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_GREEN, 2)

        # Use the full frame for classification so the model can keep
        # hand/object context needed for distracted-driving classes.
        input_tensor = preprocess_frame(frame)
        probabilities = model.predict(input_tensor, verbose=0)[0]

        prediction_buffer.append(probabilities)
        smoothed_probabilities = np.mean(np.array(prediction_buffer), axis=0)

        predicted_index = int(np.argmax(smoothed_probabilities))
        predicted_label = class_names[predicted_index]
        confidence = float(smoothed_probabilities[predicted_index])
        top_indices = np.argsort(smoothed_probabilities)[-3:][::-1]
        top_predictions = [
            f"{class_names[index]}: {smoothed_probabilities[index]:.2%}" for index in top_indices
        ]

        if (
            predicted_label in DANGEROUS_CLASSES
            and predicted_label != "closed"
            and confidence >= MIN_ALERT_CONFIDENCE
        ):
            danger_frame_count += 1
        else:
            danger_frame_count = 0

        no_face_alert = no_face_frame_count >= NO_FACE_ALERT_FRAMES
        class_alert = danger_frame_count >= ALERT_CONSECUTIVE_FRAMES
        mapped_status, mapped_color, mapped_is_danger = map_status(predicted_label, confidence)
        is_alert = class_alert or no_face_alert

        if no_face_alert:
            status_text = "ALERT: FACE NOT VISIBLE"
            status_color = COLOR_RED
        elif class_alert:
            status_text = mapped_status if mapped_is_danger else "ALERT!"
            status_color = mapped_color if mapped_is_danger else COLOR_RED
        else:
            status_text = mapped_status
            status_color = mapped_color

        fps, previous_time = update_fps(previous_time)

        cv2.putText(
            frame,
            f"Class: {predicted_label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"Confidence: {confidence:.2%}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"Status: {status_text}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            status_color,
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
        cv2.putText(
            frame,
            f"Danger Frames: {danger_frame_count}/{ALERT_CONSECUTIVE_FRAMES}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            f"No Face Frames: {no_face_frame_count}/{NO_FACE_ALERT_FRAMES}",
            (20, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            top_predictions[0],
            (20, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            top_predictions[1],
            (20, 310),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLOR_WHITE,
            2,
        )
        cv2.putText(
            frame,
            top_predictions[2],
            (20, 340),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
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
