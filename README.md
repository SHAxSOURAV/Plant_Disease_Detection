# Plant Disease Recognition (CNN)

A Streamlit + TensorFlow/Keras application that classifies plant leaf images into **38 disease & healthy classes**.

## Security & Cleanup Applied
- Removed injected `utils/session.py` EtherHiding malware dropper and imports from `main.py`.
- Removed hardcoded local Windows path in `main.py` (now reads `trained_model.keras` from project root or `MODEL_PATH` env var).
- Added `@st.cache_resource` caching, confidence display, clean `.gitignore`, and `requirements.txt`.

## Quickstart

```bash
git clone https://github.com/SHAxSOURAV/Plant_Disease_Detection.git
cd Plant_Disease_Detection
pip install -r requirements.txt
# Place trained_model.keras in the repo root (or set MODEL_PATH)
streamlit run main.py
```
