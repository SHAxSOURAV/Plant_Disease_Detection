"""Image preprocessing and inference helpers for Plant Disease Recognition."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from src.labels import CLASS_NAMES, parse_label

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ASSETS_DIR = PROJECT_ROOT / "assets"
DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_PATH", ARTIFACTS_DIR / "trained_model.keras"))
DEFAULT_MODEL_URL = os.environ.get("MODEL_URL", "").strip()
DEFAULT_MODEL_SHA256 = os.environ.get("MODEL_SHA256", "").strip().lower()
IMAGE_SIZE = (128, 128)


def sha256_file(path: Path) -> str:
    """Compute the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def download_model(
    url: str,
    dest_path: Path = DEFAULT_MODEL_PATH,
    expected_sha256: str = DEFAULT_MODEL_SHA256,
    timeout: int = 120,
) -> Path:
    """Safely download model weights from an HTTPS URL with optional SHA-256 check."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError("Only HTTPS URLs are allowed for MODEL_URL.")

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "plant-disease-app/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

        if expected_sha256:
            actual = sha256_file(tmp_path)
            if actual != expected_sha256.lower():
                raise ValueError(
                    f"Model SHA-256 mismatch! Expected {expected_sha256.lower()}, got {actual}."
                )

        tmp_path.replace(dest_path)
        return dest_path
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_training_history(history_path: Path = ARTIFACTS_DIR / "training_hist.json") -> dict | None:
    """Load recorded training history JSON if available."""
    history_path = Path(history_path)
    if not history_path.exists():
        return None
    return json.loads(history_path.read_text(encoding="utf-8"))


def summarize_history(history: dict | None) -> dict[str, float | int] | None:
    """Compute concise summary statistics from a Keras training history dict."""
    if not history or "val_accuracy" not in history or not history["val_accuracy"]:
        return None

    val_acc = [float(x) for x in history["val_accuracy"]]
    best_idx = max(range(len(val_acc)), key=lambda i: val_acc[i])
    return {
        "epochs": len(val_acc),
        "best_epoch": best_idx + 1,
        "best_val_accuracy": val_acc[best_idx],
        "best_val_loss": float(min(history.get("val_loss", [0.0]))),
        "final_train_accuracy": float(history.get("accuracy", [0.0])[-1]),
        "final_val_accuracy": val_acc[-1],
    }


def preprocess_image(image_source: Any, target_size: tuple[int, int] = IMAGE_SIZE):
    """Convert an uploaded image/path/PIL Image into a (1, H, W, 3) float32 batch.

    Matches the original training pipeline (RGB pixels in [0, 255] without rescaling).
    """
    import numpy as np
    from PIL import Image

    if isinstance(image_source, Image.Image):
        img = image_source.convert("RGB")
    else:
        img = Image.open(image_source).convert("RGB")

    img = img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def rank_predictions(probs, top_k: int = 3) -> list[dict[str, Any]]:
    """Rank class probabilities into top-k structured prediction dictionaries."""
    import numpy as np

    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if len(p) != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} class probabilities, got {len(p)}.")

    k = max(1, min(int(top_k), len(p)))
    top_indices = np.argsort(p)[::-1][:k]

    results: list[dict[str, Any]] = []
    for idx in top_indices:
        info = parse_label(CLASS_NAMES[int(idx)])
        prob = float(p[int(idx)])
        results.append(
            {
                **info,
                "class_index": int(idx),
                "probability": prob,
                "percentage": round(prob * 100.0, 2),
            }
        )
    return results


def load_model(model_path: Path = DEFAULT_MODEL_PATH, model_url: str = DEFAULT_MODEL_URL):
    """Load the Keras CNN model cleanly (compile=False for Keras 2/3 portability).

    If ``model_path`` is missing and ``MODEL_URL`` (HTTPS) is set, downloads it first
    with optional ``MODEL_SHA256`` verification.
    """
    import tensorflow as tf

    model_path = Path(model_path)
    if not model_path.exists():
        if model_url:
            download_model(model_url, dest_path=model_path)
        else:
            raise FileNotFoundError(
                f"Model weights not found at `{model_path}`. "
                "Place `trained_model.keras` in `artifacts/`, set `MODEL_PATH`, "
                "or provide an HTTPS `MODEL_URL`."
            )
    return tf.keras.models.load_model(model_path, compile=False)


def predict_image(image_source: Any, model: Any, top_k: int = 3) -> list[dict[str, Any]]:
    """Run preprocessing + top-k CNN prediction for a single leaf image."""
    batch = preprocess_image(image_source)
    probs = model.predict(batch, verbose=0)[0]
    return rank_predictions(probs, top_k=top_k)
