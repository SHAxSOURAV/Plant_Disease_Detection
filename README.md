# Plant Disease Recognition (CNN)

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-structured **TensorFlow/Keras CNN** & **Streamlit** web application for classifying plant leaf images across **38 disease & healthy classes (14 crops)**.

---

## Features

- **Disease Recognition Tab:** Upload a leaf image (JPG/PNG) for instant classification with Top-K candidate probabilities, bar chart, **Grad-CAM attention heatmap**, and **symptoms/care/prevention tips**.
- **Training Metrics Tab:** Interactive accuracy and loss curves loaded straight from [`artifacts/training_hist.json`](artifacts/training_hist.json).
- **Disease Guide Tab:** Browse symptoms, care actions, and prevention guidance for all 38 classes.
- **About & Crops Tab:** Full dataset summary, architecture overview, and list of all 38 class labels.
- **Cached Loading & Optional HTTPS Auto-Download:** `@st.cache_resource` loads the CNN once per session and supports optional `MODEL_URL` (HTTPS only) + `MODEL_SHA256` checksum verification.
- **Clean Retraining CLI:** `src/train.py` uses a single `Input(shape=(128, 128, 3))` layer, `Dropout`, `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint`.

---

## Recorded Training Performance

From the saved 10-epoch training run ([`artifacts/training_hist.json`](artifacts/training_hist.json)):

| Metric | Value |
|---|---:|
| **Training Images** | 70,295 |
| **Validation Images** | 17,572 |
| **Best Validation Accuracy** | **93.67%** |
| **Best Validation Loss** | **0.2184** |
| **Final Train Accuracy (Epoch 10)** | **94.35%** |
| **Final Val Accuracy (Epoch 10)** | **91.28%** |

---

## Project Structure

```text
Plant_Disease_Detection/
├── main.py                      # Streamlit web application
├── src/
│   ├── __init__.py
│   ├── disease_info.py          # Symptoms, care & prevention tips (all 38 classes)
│   ├── gradcam.py               # Grad-CAM heatmap overlay (no OpenCV required)
│   ├── labels.py                # 38 canonical class names & display formatter
│   ├── predict.py               # Preprocessing, HTTPS downloader, top-k ranking
│   └── train.py                 # Reproducible CNN training CLI
├── tests/
│   └── test_predict.py          # Unit tests for labels, preprocessing & ranking
├── artifacts/
│   └── training_hist.json       # Recorded 10-epoch training metrics
├── assets/
│   └── logo.jpg                 # App banner image
├── notebooks/
│   ├── 01_training.ipynb        # Original CNN training notebook
│   └── 02_testing.ipynb         # Single-image inference notebook (paths fixed)
├── requirements.txt             # Runtime dependencies
├── requirements-dev.txt         # Training, notebook & test dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Clone & install dependencies

```bash
git clone https://github.com/SHAxSOURAV/Plant_Disease_Detection.git
cd Plant_Disease_Detection

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add the trained model weights

The trained CNN weights file (`trained_model.keras`) is not stored in Git due to size. Either:
- Place `trained_model.keras` in `artifacts/trained_model.keras`, or
- Set `MODEL_PATH` to a local file path, or
- Set `MODEL_URL` (HTTPS link from GitHub Releases / Hugging Face Hub) and optionally `MODEL_SHA256` for verified auto-download on startup, or
- Retrain using `src/train.py` (see below).

### 3. Run the Streamlit app

```bash
streamlit run main.py
```

---

## Training & Testing

```bash
pip install -r requirements-dev.txt
python -m src.train --train-dir path/to/train --val-dir path/to/valid --epochs 15
pytest
```

---

## Security & Notes

- Earlier injected `utils/session.py` EtherHiding malware and legacy commits were completely removed and purged from Git history.
- Hardcoded local Windows paths were removed from `main.py` and `notebooks/02_testing.ipynb`.

## License

Released under the [MIT License](LICENSE).
