"""Canonical class labels and display helpers for the 38-class PlantVillage CNN."""

from __future__ import annotations

CLASS_NAMES: list[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def parse_label(raw_label: str) -> dict[str, object]:
    """Split a PlantVillage class label into readable crop, condition, and health flag."""
    if "___" in raw_label:
        crop_raw, cond_raw = raw_label.split("___", 1)
    else:
        crop_raw, cond_raw = "Unknown", raw_label

    crop = crop_raw.replace("_", " ").replace(" ,", ",").strip()
    condition = cond_raw.replace("_", " ").strip()
    is_healthy = condition.lower() == "healthy"
    display = f"{crop} — {condition.title() if is_healthy else condition}"

    return {
        "raw": raw_label,
        "crop": crop,
        "condition": condition.title() if is_healthy else condition,
        "is_healthy": is_healthy,
        "display": display,
    }


def get_unique_crops() -> list[str]:
    """Return sorted unique crop names covered by the classifier."""
    return sorted({str(parse_label(name)["crop"]) for name in CLASS_NAMES})
