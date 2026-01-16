import streamlit as st
import pandas as pd
import joblib

# ==============================
# Load Model Bundle
# ==============================
bundle = joblib.load("models/credit_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

# ==============================
# Page Config
# ==============================
st.set_page_config(page_title="Credit Risk Prediction", layout="wide")

st.title("💳 Credit Risk Prediction System")
st.markdown("### AI-based Loan Risk Assessment")

# ==============================
# User Inputs
# ==============================
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100)
    income = st.number_input("Annual Income", 1000, 10_000_000)
    dependents = st.number_input("Dependents", 0, 10)
    employment = st.selectbox(
        "Employment Type",
        ["Salaried", "Self-Employed", "Unemployed"]
    )
    marital = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

with col2:
    loan_amount = st.number_input("Loan Amount", 5000, 50_000_000)
    loan_duration = st.selectbox(
        "Loan Duration (Months)",
        [12, 24, 36, 48, 60]
    )
    credit_score = st.slider("Credit Score", 300, 900)
    prev_defaults = st.number_input("Previous Defaults", 0, 10)
    repayment = st.selectbox(
        "Repayment History",
        ["Excellent", "Good", "Average", "Poor"]
    )

# ==============================
# Prediction
# ==============================
if st.button("🔍 Predict Credit Risk"):
    input_data = {
        "Age": age,
        "Income": income,
        "Dependents": dependents,
        "Loan_Amount": loan_amount,
        "Loan_Duration_Months": loan_duration,
        "Credit_Score": credit_score,
        "Previous_Defaults": prev_defaults,
        "Employment_Type_" + employment: 1,
        "Marital_Status_" + marital: 1,
        "Repayment_History_" + repayment: 1
    }

    input_df = pd.DataFrame([input_data])
    input_df = input_df.reindex(columns=features, fill_value=0)

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")

    if prediction == 1:
        st.error(f"🔴 **HIGH RISK APPLICANT**\n\nRisk Probability: {probability:.2%}")
    else:
        st.success(f"🟢 **LOW RISK APPLICANT**\n\nApproval Confidence: {(1 - probability):.2%}")
