"""Unit tests for Plant Disease labels, disease info, Grad-CAM, preprocessing, and ranking."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.disease_info import DISEASE_GUIDES, get_disease_guide, validate_all_classes_covered
from src.gradcam import apply_heatmap_colormap, overlay_heatmap
from src.labels import CLASS_NAMES, get_unique_crops, parse_label
from src.predict import download_model, preprocess_image, rank_predictions, summarize_history


def test_class_count_and_crops():
    assert len(CLASS_NAMES) == 38
    crops = get_unique_crops()
    assert len(crops) == 14
    assert "Tomato" in crops and "Apple" in crops


def test_parse_label_healthy_and_diseased():
    healthy = parse_label("Apple___healthy")
    assert healthy["crop"] == "Apple"
    assert healthy["is_healthy"] is True
    assert "Healthy" in str(healthy["display"])

    diseased = parse_label("Potato___Early_blight")
    assert diseased["crop"] == "Potato"
    assert diseased["is_healthy"] is False
    assert diseased["condition"] == "Early blight"


def test_all_disease_guides_complete():
    assert validate_all_classes_covered()
    assert len(DISEASE_GUIDES) == len(CLASS_NAMES)
    for name in CLASS_NAMES:
        g = get_disease_guide(name)
        assert g["symptoms"].strip()
        assert g["care"].strip()
        assert g["prevention"].strip()


def test_preprocess_image_shape_and_dtype():
    img = Image.new("RGBA", (300, 200), (10, 120, 40, 255))
    arr = preprocess_image(img)
    assert arr.shape == (1, 128, 128, 3)
    assert arr.dtype == np.float32


def test_gradcam_colormap_and_overlay():
    heatmap = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    cmap = apply_heatmap_colormap(heatmap)
    assert cmap.shape == (8, 8, 3)
    assert cmap.dtype == np.uint8

    base = Image.new("RGB", (128, 128), (40, 120, 50))
    overlay = overlay_heatmap(base, heatmap, alpha=0.4)
    assert isinstance(overlay, Image.Image)
    assert overlay.size == (128, 128)


def test_download_model_rejects_non_https():
    try:
        download_model("http://example.com/model.keras")
    except ValueError:
        return
    raise AssertionError("Expected ValueError for non-HTTPS URL")


def test_rank_predictions_orders_descending():
    probs = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    probs[3] = 0.70   # Apple___healthy
    probs[20] = 0.20  # Potato___Early_blight
    probs[0] = 0.10   # Apple___Apple_scab

    top = rank_predictions(probs, top_k=3)
    assert len(top) == 3
    assert top[0]["raw"] == "Apple___healthy"
    assert top[0]["percentage"] == 70.0
    assert top[1]["raw"] == "Potato___Early_blight"
    assert top[2]["raw"] == "Apple___Apple_scab"


def test_summarize_history():
    hist = {
        "accuracy": [0.6, 0.9],
        "val_accuracy": [0.7, 0.85],
        "val_loss": [0.5, 0.3],
    }
    s = summarize_history(hist)
    assert s is not None
    assert s["epochs"] == 2
    assert s["best_epoch"] == 2
    assert s["best_val_accuracy"] == 0.85
    assert s["best_val_loss"] == 0.3
