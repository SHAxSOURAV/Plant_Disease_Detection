"""Streamlit web application for 38-class Plant Disease Recognition."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.labels import CLASS_NAMES, get_unique_crops
from src.predict import (
    ASSETS_DIR,
    DEFAULT_MODEL_PATH,
    load_model,
    load_training_history,
    predict_image,
    summarize_history,
)

st.set_page_config(
    page_title="Plant Disease Recognition",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading CNN model...")
def get_model():
    return load_model(DEFAULT_MODEL_PATH)


def main() -> None:
    history = load_training_history()
    summary = summarize_history(history)
    crops = get_unique_crops()
    model_available = DEFAULT_MODEL_PATH.exists()

    # Sidebar
    with st.sidebar:
        st.header("Model Status")
        if model_available:
            st.success(f"Model ready (`{DEFAULT_MODEL_PATH.name}`)")
        else:
            st.warning(
                "Weights file missing (`artifacts/trained_model.keras`). "
                "Place it in `artifacts/` or set `MODEL_PATH` to enable live predictions."
            )

        c1, c2 = st.columns(2)
        c1.metric("Classes", len(CLASS_NAMES))
        c2.metric("Crops", len(crops))

        if summary:
            st.metric("Best Val Accuracy", f"{summary['best_val_accuracy'] * 100:.2f}%")
            st.caption(f"Best epoch: **{summary['best_epoch']} / {summary['epochs']}** · Val loss: **{summary['best_val_loss']:.4f}**")

        st.divider()
        top_k = st.slider("Top-K predictions", min_value=1, max_value=5, value=3)
        st.divider()
        st.caption("Built with TensorFlow/Keras and Streamlit.")

    # Main layout
    st.title("Plant Disease Recognition")
    st.markdown(
        "Identify plant leaf diseases across **38 classes and 14 crops** using a Convolutional Neural Network (CNN)."
    )

    tab_predict, tab_metrics, tab_about = st.tabs(["Disease Recognition", "Training Metrics", "About & Crops"])

    # --- Tab 1: Recognition ---
    with tab_predict:
        col_img, col_out = st.columns([1.0, 1.2], gap="large")
        with col_img:
            uploaded = st.file_uploader("Upload a plant leaf image", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                st.image(uploaded, caption="Uploaded Leaf Image", use_container_width=True)
            else:
                logo_path = ASSETS_DIR / "logo.jpg"
                if logo_path.exists():
                    st.image(str(logo_path), caption="Plant Disease Recognition", use_container_width=True)

        with col_out:
            st.subheader("Diagnosis Output")
            if uploaded is None:
                st.info("Upload a clear leaf photo (JPG/PNG) on the left to run classification.")
            elif not model_available:
                st.error(
                    f"Model weights not found at `{DEFAULT_MODEL_PATH}`. "
                    "Train with `python -m src.train --train-dir ... --val-dir ...` "
                    "or download `trained_model.keras` into `artifacts/`."
                )
            elif st.button("Analyze Leaf", type="primary", use_container_width=True):
                try:
                    model = get_model()
                    preds = predict_image(uploaded, model, top_k=top_k)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                else:
                    best = preds[0]
                    if best["is_healthy"]:
                        st.success(f"**{best['display']}** — Healthy leaf!")
                    else:
                        st.error(f"**{best['display']}**")

                    st.metric("Confidence", f"{best['percentage']:.2f}%")
                    st.progress(min(max(best["probability"], 0.0), 1.0))

                    if len(preds) > 1:
                        st.markdown(f"#### Top {len(preds)} Candidates")
                        chart_df = pd.DataFrame(
                            [{"Class": p["display"], "Confidence (%)": p["percentage"]} for p in preds]
                        ).set_index("Class")
                        st.bar_chart(chart_df)
                        st.dataframe(chart_df, use_container_width=True)

    # --- Tab 2: Training Metrics ---
    with tab_metrics:
        st.subheader("Recorded CNN Training History")
        if not history or not summary:
            st.info("No `artifacts/training_hist.json` found.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Best Val Accuracy", f"{summary['best_val_accuracy'] * 100:.2f}%")
            m2.metric("Best Val Loss", f"{summary['best_val_loss']:.4f}")
            m3.metric("Final Train Acc", f"{summary['final_train_accuracy'] * 100:.2f}%")
            m4.metric("Best Epoch", f"{summary['best_epoch']} / {summary['epochs']}")

            epochs = list(range(1, summary["epochs"] + 1))
            c_acc, c_loss = st.columns(2)
            with c_acc:
                st.markdown("**Accuracy Curve**")
                acc_df = pd.DataFrame(
                    {"Train Accuracy": history["accuracy"], "Val Accuracy": history["val_accuracy"]},
                    index=epochs,
                )
                acc_df.index.name = "Epoch"
                st.line_chart(acc_df)
            with c_loss:
                st.markdown("**Loss Curve**")
                loss_df = pd.DataFrame(
                    {"Train Loss": history["loss"], "Val Loss": history["val_loss"]},
                    index=epochs,
                )
                loss_df.index.name = "Epoch"
                st.line_chart(loss_df)

            st.caption(
                "Note: Validation loss started rising after epoch ~6–7 in the original run; "
                "`src/train.py` adds `Dropout`, `EarlyStopping`, and `ReduceLROnPlateau` to reduce overfitting."
            )

    # --- Tab 3: About & Crops ---
    with tab_about:
        st.subheader("Dataset & Architecture")
        st.markdown(
            "- **Training images:** 70,295\n"
            "- **Validation images:** 17,572\n"
            "- **Input resolution:** `128 × 128 × 3` (RGB)\n"
            "- **Architecture:** 4× (`Conv2D` → `Conv2D` → `MaxPool2D`) → `Flatten` → `Dense(1024)` → `Dense(38, softmax)`"
        )
        st.subheader(f"Covered Crops ({len(crops)})")
        st.write(", ".join(crops))
        with st.expander("View all 38 class labels"):
            st.code("\n".join(CLASS_NAMES), language="text")


if __name__ == "__main__":
    main()
