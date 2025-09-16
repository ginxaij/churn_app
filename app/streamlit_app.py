import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
import json

# Paths
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
CFG_PATH = ROOT / "config.yaml"

# Config loader (tiny)
def load_yaml(path):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

cfg = load_yaml(CFG_PATH)
MODEL_PATH = ROOT / cfg["model_path"]
LOG_PATH = ROOT / cfg["log_path"]
METRICS_PATH = ROOT / cfg["metrics_path"]

# Load model
pipe = joblib.load(MODEL_PATH)

# UI
st.set_page_config(page_title="Churn Risk Predictor", page_icon="📉", layout="centered")
st.title("📉 Churn Risk Predictor (Telco)")

# Show training metrics
with st.expander("Model Metrics"):
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        st.json(metrics)
    else:
        st.info("Train the model first: `python src/train.py`")

st.write("Enter customer details and click **Predict**.")

# Input form
with st.form("inputs"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        SeniorCitizen = st.selectbox("SeniorCitizen", [0, 1])
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
        PhoneService = st.selectbox("PhoneService", ["Yes", "No"])
        MultipleLines = st.selectbox("MultipleLines", ["No phone service", "No", "Yes"])
        InternetService = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("OnlineSecurity", ["No", "Yes", "No internet service"])
        OnlineBackup = st.selectbox("OnlineBackup", ["No", "Yes", "No internet service"])

    with col2:
        DeviceProtection = st.selectbox("DeviceProtection", ["No", "Yes", "No internet service"])
        TechSupport = st.selectbox("TechSupport", ["No", "Yes", "No internet service"])
        StreamingTV = st.selectbox("StreamingTV", ["No", "Yes", "No internet service"])
        StreamingMovies = st.selectbox("StreamingMovies", ["No", "Yes", "No internet service"])
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("PaperlessBilling", ["Yes", "No"])
        PaymentMethod = st.selectbox("PaymentMethod", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        tenure = st.number_input("tenure (months)", min_value=0, max_value=1000, value=12)
        MonthlyCharges = st.number_input("MonthlyCharges", min_value=0.0, value=70.0, step=0.5)
        TotalCharges = st.number_input("TotalCharges", min_value=0.0, value=840.0, step=1.0)

    threshold = st.slider("Alert threshold", min_value=0.05, max_value=0.95, value=float(cfg["threshold"]), step=0.05)

    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "tenure": tenure,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

    prob = float(pipe.predict_proba(row)[:, 1][0])
    pred = 1 if prob >= threshold else 0

    st.subheader("Result")
    st.metric("Churn risk score", f"{prob:.2f}")
    st.write("Predicted class:", "**High Risk**" if pred == 1 else "Low Risk")

    # Log prediction
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_row = row.copy()
    log_row.insert(0, "timestamp", datetime.utcnow().isoformat())
    log_row["risk_score"] = prob
    log_row["pred_class"] = pred
    header = not LOG_PATH.exists()
    log_row.to_csv(LOG_PATH, mode="a", index=False, header=header)

    st.success("Logged this prediction to data/predictions_log.csv")
