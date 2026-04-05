"""Configuration for the driver monitoring prototypes."""

from collections import deque

# MediaPipe Face Mesh indices for the left and right eye contours.
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Drowsiness rule: EAR below threshold for N consecutive frames.
EAR_THRESHOLD = 0.25
CONSECUTIVE_FRAMES = 20

# Simple rolling-window smoothing to reduce overlay jitter.
EAR_SMOOTHING_WINDOW = 5

# Webcam and rendering defaults.
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# MediaPipe tuning for better real-time responsiveness.
FACE_MESH_CONFIG = {
    "max_num_faces": 1,
    "refine_landmarks": True,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}

# On-screen colors in BGR format for OpenCV rendering.
COLOR_GREEN = (0, 200, 0)
COLOR_RED = (0, 0, 255)
COLOR_CYAN = (255, 255, 0)
COLOR_WHITE = (255, 255, 255)

# Dataset-based driver state classification settings.
DATASET_PATH = r"C:\Users\maryem\Downloads\archive (1)\Thesis_dataset2"
CLASSIFIER_MODEL_PATH = r"C:\Users\maryem\Downloads\cc\cc\models\driver_state_classifier.keras"
CLASS_LABELS_PATH = r"C:\Users\maryem\Downloads\cc\cc\models\driver_state_labels.json"
TRAIN_IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 8
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Classes that should trigger an on-screen danger alert in the live app.
DANGEROUS_CLASSES = {"closed", "DangerousDriving", "Distracted", "Drinking", "Yawn"}
SAFE_CLASSES = {"Openeye", "SafeDriving"}
DROWSY_CLASSES = {"Yawn"}
DISTRACTED_CLASSES = {"DangerousDriving", "Distracted", "Drinking"}

# Smooth live predictions using the average of the latest N probability vectors.
PREDICTION_SMOOTHING_WINDOW = 5
ALERT_CONSECUTIVE_FRAMES = 12
NO_FACE_ALERT_FRAMES = 20
MIN_ALERT_CONFIDENCE = 0.80


def create_ear_buffer() -> deque:
    """Create a fixed-size buffer for smoothed EAR values."""
    return deque(maxlen=EAR_SMOOTHING_WINDOW)


def create_prediction_buffer() -> deque:
    """Create a fixed-size buffer for smoothed class probabilities."""
    return deque(maxlen=PREDICTION_SMOOTHING_WINDOW)
