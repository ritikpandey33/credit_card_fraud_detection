
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import warnings
from pathlib import Path

# Suppress sklearn version warnings
warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(page_title="Credit Card Fraud Detector", layout="wide")

st.title("💳 Credit Card Fraud Detector — Ensemble ML")
st.write("Upload a CSV of transactions (columns: Time, V1..V28, Amount). The app will output predictions and fraud probabilities.")

ART_DIR = Path("artifacts")
MODEL_PATH = ART_DIR / "model.pkl"
COLUMNS_PATH = ART_DIR / "columns.json"

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not COLUMNS_PATH.exists():
        return None, None
    try:
        model = joblib.load(MODEL_PATH)
        with open(COLUMNS_PATH, "r") as f:
            columns = json.load(f)
        return model, columns
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

model, columns = load_artifacts()

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Fraud Threshold (default 0.5)", 0.05, 0.95, 0.50, 0.01)

if model is None:
    st.warning("Artifacts not found. Please run the notebook to train and export the model (artifacts/model.pkl & artifacts/columns.json).")
    st.stop()

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    # Ensure correct column order / presence
    missing = [c for c in columns if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
    else:
        df = df[columns]
        # Predict probabilities using the trained pipeline
        try:
            probs = model.predict_proba(df)[:, 1]
        except Exception:
            # Some classifiers (if configured) may not support predict_proba; fallback to decision_function
            if hasattr(model, "decision_function"):
                scores = model.decision_function(df)
                # Min-max normalize to 0-1
                probs = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
            else:
                probs = model.predict(df)

        preds = (probs >= threshold).astype(int)
        out = df.copy()
        out["fraud_probability"] = probs
        out["fraud_pred"] = preds

        st.subheader("Prediction Summary")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", len(out))
        with col2:
            st.metric("Predicted Frauds", int(out["fraud_pred"].sum()))
        with col3:
            st.metric("Max Fraud Probability", float(out["fraud_probability"].max()))

        st.subheader("Top Suspected Transactions")
        st.dataframe(out.sort_values("fraud_probability", ascending=False).head(25), use_container_width=True)

        st.download_button("Download Predictions CSV", out.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv")
else:
    st.info("Awaiting CSV upload...")
