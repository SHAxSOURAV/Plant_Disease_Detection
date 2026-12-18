"""Reproducible training script for the 38-class Plant Disease CNN.

Improvements over the original notebook:
- Clean single ``Input(shape=(128, 128, 3))`` layer (removed duplicate ``input_shape``).
- Adds ``Dropout`` regularization and ``EarlyStopping`` + ``ModelCheckpoint``
  to prevent the late-epoch overfitting seen in the original 10-epoch run.
- Exports ``artifacts/trained_model.keras``, ``artifacts/training_hist.json``,
  and ``artifacts/metrics.json``.

Usage:
    python -m src.train --train-dir path/to/train --val-dir path/to/valid --epochs 15
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.labels import CLASS_NAMES
from src.predict import ARTIFACTS_DIR, IMAGE_SIZE


def build_cnn_model(input_shape: tuple[int, int, int] = (128, 128, 3), num_classes: int = len(CLASS_NAMES)):
    """Build the VGG-style Sequential CNN architecture."""
    from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPool2D
    from tensorflow.keras.models import Sequential

    model = Sequential(
        [
            Input(shape=input_shape),
            Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            Conv2D(32, kernel_size=3, activation="relu"),
            MaxPool2D(pool_size=2, strides=2),
            Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            Conv2D(64, kernel_size=3, activation="relu"),
            MaxPool2D(pool_size=2, strides=2),
            Conv2D(128, kernel_size=3, padding="same", activation="relu"),
            Conv2D(128, kernel_size=3, activation="relu"),
            MaxPool2D(pool_size=2, strides=2),
            Conv2D(256, kernel_size=3, padding="same", activation="relu"),
            Conv2D(256, kernel_size=3, activation="relu"),
            MaxPool2D(pool_size=2, strides=2),
            Dropout(0.25),
            Flatten(),
            Dense(1024, activation="relu"),
            Dropout(0.4),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(
    train_dir: Path,
    val_dir: Path,
    artifacts_dir: Path = ARTIFACTS_DIR,
    epochs: int = 15,
    batch_size: int = 32,
) -> dict:
    """Train the CNN from directory datasets and save model + history + metrics."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "trained_model.keras"

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        color_mode="rgb",
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        color_mode="rgb",
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model = build_cnn_model(input_shape=(*IMAGE_SIZE, 3), num_classes=len(train_ds.class_names))

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ModelCheckpoint(filepath=str(model_path), monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (artifacts_dir / "training_hist.json").write_text(json.dumps(hist_dict, indent=2), encoding="utf-8")

    best_val_acc = max(hist_dict["val_accuracy"])
    best_val_loss = min(hist_dict["val_loss"])
    metrics = {
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "epochs_run": len(hist_dict["val_accuracy"]),
        "num_classes": len(train_ds.class_names),
        "best_val_accuracy": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved artifacts to:", artifacts_dir)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Plant Disease CNN model.")
    parser.add_argument("--train-dir", type=Path, required=True, help="Path to training image directory")
    parser.add_argument("--val-dir", type=Path, required=True, help="Path to validation image directory")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        artifacts_dir=args.artifacts,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
