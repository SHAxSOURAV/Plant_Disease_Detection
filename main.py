"""Streamlit web app for Plant Disease Recognition."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "trained_model.keras"))
LOGO_PATH = BASE_DIR / "logo.jpg"

CLASS_NAMES = [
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


@st.cache_resource(show_spinner="Loading plant disease model...")
def load_disease_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. Place `trained_model.keras` in the project root "
            "or set the `MODEL_PATH` environment variable."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def model_prediction(test_image, model) -> tuple[int, float]:
    image = tf.keras.preprocessing.image.load_img(test_image, target_size=(128, 128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.expand_dims(input_arr, axis=0)
    predictions = model.predict(input_arr, verbose=0)[0]
    result_index = int(np.argmax(predictions))
    confidence = float(predictions[result_index]) * 100.0
    return result_index, confidence


st.set_page_config(page_title="Plant Disease Recognition", page_icon="🌿", layout="wide")
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page", ["Home", "About", "Disease Recognition"])

if app_mode == "Home":
    st.title("Welcome to Plant Disease Recognition")
    st.write("Upload a plant leaf image to predict among 38 plant disease & healthy classes.")
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), caption="Plant Disease Recognition")

elif app_mode == "About":
    st.title("About")
    st.write("Built with TensorFlow/Keras and Streamlit for plant leaf disease recognition.")
    st.write("- **Training images:** 70,295")
    st.write("- **Validation images:** 17,572")
    st.write(f"- **Classes:** {len(CLASS_NAMES)}")

elif app_mode == "Disease Recognition":
    st.title("Disease Recognition")
    test_image = st.file_uploader("Upload Leaf Image", type=["jpg", "jpeg", "png"])
    if test_image is not None:
        st.image(test_image, caption="Uploaded Image", use_container_width=True)
        try:
            model = load_disease_model()
            result_index, confidence = model_prediction(test_image, model)
            label = CLASS_NAMES[result_index].replace("___", " — ").replace("_", " ")
            st.success(f"**Prediction:** {label} ({confidence:.1f}% confidence)")
        except Exception as exc:
            st.error(str(exc))
