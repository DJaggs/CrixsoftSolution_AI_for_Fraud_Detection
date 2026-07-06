"""
streamlit_app.py
-----------------
A small interactive demo UI for the fraud detection model. Great for the
LinkedIn video walkthrough since it visually shows a prediction happening.

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import joblib
import pandas as pd
import streamlit as st

from preprocess import FEATURE_COLUMNS

st.set_page_config(page_title="AI Fraud Detection Demo", page_icon="💳")

st.title("💳 AI Fraud Detection")
st.write(
    "Enter transaction details below to check the model's fraud risk score. "
    "Built for the Crixsoft Solution AI internship project."
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/fraud_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler


model, scaler = load_artifacts()

col1, col2 = st.columns(2)
with col1:
    distance_from_home = st.number_input("Distance from home (km)", 0.0, 1000.0, 10.0)
    distance_from_last_transaction = st.number_input("Distance from last transaction (km)", 0.0, 1000.0, 5.0)
    ratio_to_median_purchase_price = st.number_input("Ratio to median purchase price", 0.0, 20.0, 1.0)
    amount = st.number_input("Transaction amount ($)", 0.0, 10000.0, 60.0)
    transaction_hour = st.slider("Transaction hour (0-23)", 0, 23, 14)

with col2:
    repeat_retailer = st.selectbox("Repeat retailer?", ["Yes", "No"])
    used_chip = st.selectbox("Used chip?", ["Yes", "No"])
    used_pin_number = st.selectbox("Used PIN?", ["Yes", "No"])
    online_order = st.selectbox("Online order?", ["Yes", "No"])

if st.button("Check Transaction", type="primary"):
    row = pd.DataFrame([[
        distance_from_home,
        distance_from_last_transaction,
        ratio_to_median_purchase_price,
        amount,
        transaction_hour,
        1 if repeat_retailer == "Yes" else 0,
        1 if used_chip == "Yes" else 0,
        1 if used_pin_number == "Yes" else 0,
        1 if online_order == "Yes" else 0,
    ]], columns=FEATURE_COLUMNS)

    row_scaled = scaler.transform(row)
    prob = model.predict_proba(row_scaled)[0, 1]

    if prob >= 0.5:
        st.error(f"⚠️ FRAUD RISK — {prob*100:.1f}% probability")
    else:
        st.success(f"✅ Looks legitimate — {prob*100:.1f}% fraud probability")
