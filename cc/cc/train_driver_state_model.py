"""Train a stronger driver-state classifier using the local thesis dataset."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import (
    BATCH_SIZE,
    CLASSIFIER_MODEL_PATH,
    CLASS_LABELS_PATH,
    DATASET_PATH,
    EPOCHS,
    RANDOM_SEED,
    TRAIN_IMAGE_SIZE,
    VALIDATION_SPLIT,
)

AUTOTUNE = tf.data.AUTOTUNE


def load_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset, list[str], dict[int, float]]:
    """Load training/validation datasets and compute class weights."""
    dataset_dir = Path(DATASET_PATH)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=RANDOM_SEED,
        image_size=TRAIN_IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=RANDOM_SEED,
        image_size=TRAIN_IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    counts = Counter()
    for _, labels in train_ds.unbatch():
        counts[int(labels.numpy())] += 1

    total = sum(counts.values())
    num_classes = len(class_names)
    class_weights = {
        class_id: total / (num_classes * class_count)
        for class_id, class_count in counts.items()
    }

    train_ds = train_ds.shuffle(500).prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names, class_weights


def build_model(num_classes: int) -> tuple[keras.Model, keras.Model]:
    """Create a transfer-learning model with augmentation."""
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )

    base_model = keras.applications.MobileNetV2(
        input_shape=(TRAIN_IMAGE_SIZE[0], TRAIN_IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(TRAIN_IMAGE_SIZE[0], TRAIN_IMAGE_SIZE[1], 3))
    x = data_augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="driver_state_classifier")
    return model, base_model


def compile_model(model: keras.Model, learning_rate: float) -> None:
    """Compile the model with Adam optimizer."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def main() -> None:
    """Train, fine-tune, and save the classifier model."""
    print(f"Loading dataset from: {DATASET_PATH}")
    train_ds, val_ds, class_names, class_weights = load_datasets()
    print("Classes:", class_names)
    print("Class weights:", class_weights)

    model, base_model = build_model(num_classes=len(class_names))
    compile_model(model, learning_rate=1e-3)

    os.makedirs(Path(CLASSIFIER_MODEL_PATH).parent, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=CLASSIFIER_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    warmup_epochs = max(2, math.ceil(EPOCHS / 2))
    fine_tune_epochs = max(2, EPOCHS - warmup_epochs)

    print(f"Warm-up training for {warmup_epochs} epochs...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    # Fine-tune the upper part of the backbone so the model adapts to the dataset.
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False

    compile_model(model, learning_rate=1e-4)
    print(f"Fine-tuning for {fine_tune_epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs + fine_tune_epochs,
        initial_epoch=warmup_epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    model = tf.keras.models.load_model(CLASSIFIER_MODEL_PATH)
    model.save(CLASSIFIER_MODEL_PATH)

    with open(CLASS_LABELS_PATH, "w", encoding="utf-8") as labels_file:
        json.dump(class_names, labels_file, indent=2)

    best_val_acc = max(history.history.get("val_accuracy", [0.0]))
    print(f"Training finished. Best validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {CLASSIFIER_MODEL_PATH}")
    print(f"Labels saved to: {CLASS_LABELS_PATH}")


if __name__ == "__main__":
    main()
