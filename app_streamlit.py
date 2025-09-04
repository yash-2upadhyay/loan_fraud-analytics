import streamlit as st
import pandas as pd
from utils import load_model, feature_contribution

st.set_page_config(page_title="Loan Risk & Fraud Analytics", page_icon="✅", layout="centered")

st.title("Loan Risk & Fraud Analytics (Demo)")

loan_model, loan_feats, loan_metrics = load_model("models/loan_rf.pkl")
fraud_model, fraud_feats, fraud_metrics = load_model("models/fraud_rf.pkl")

st.subheader("Loan Default Risk Scoring")
with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input("Annual Income (₹)", min_value=50000, max_value=10000000, value=900000, step=10000)
        loan_amount = st.number_input("Loan Amount (₹)", min_value=50000, max_value=10000000, value=1500000, step=10000)
        term_months = st.selectbox("Term (months)", [120, 180, 240, 300, 360], index=2)
        interest_rate = st.number_input("Interest Rate (%)", min_value=6.0, max_value=24.0, value=9.2, step=0.1)
    with col2:
        ltv = st.number_input("LTV (%)", min_value=10.0, max_value=95.0, value=65.0, step=0.1)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=720, step=1)
        years_employed = st.number_input("Years Employed", min_value=0, max_value=40, value=4, step=1)
        delinq_12m = st.selectbox("Delinquency in last 12m", [0,1,2,3], index=0)

    submitted = st.form_submit_button("Score Loan ➜")
    if submitted:
        row = pd.DataFrame([{
            "income": income, "loan_amount": loan_amount, "term_months": term_months,
            "interest_rate": interest_rate, "ltv": ltv, "credit_score": credit_score,
            "years_employed": years_employed, "delinq_12m": delinq_12m
        }])
        prob = loan_model.predict_proba(row)[0,1]
        decision = "Approve" if prob < 0.25 else ("Review" if prob < 0.5 else "Reject")
        st.metric("Probability of Default", f"{prob:.2%}", help=f"AUC≈{loan_metrics.get('auc','-')}, F1≈{loan_metrics.get('f1','-')}")
        st.success(f"Decision: **{decision}**")
        st.caption("Top factors (global importance):")
        top = feature_contribution(loan_model, row, loan_feats)
        for feat, imp in top:
            st.write(f"- {feat}: {imp:.3f}")

st.subheader("Transaction Fraud Scoring")
with st.form("fraud_form"):
    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input("Amount (₹)", min_value=1.0, max_value=500000.0, value=12000.0, step=100.0)
        is_international = st.selectbox("Is International?", [0,1], index=0)
        is_chip = st.selectbox("Chip Transaction?", [0,1], index=1)
    with col2:
        merchant_risk = st.selectbox("Merchant Risk (1=Low..5=High)", [1,2,3,4,5], index=2)
        past_chargebacks = st.number_input("Past Chargebacks", min_value=0, max_value=20, value=0, step=1)

    submitted_f = st.form_submit_button("Score Transaction ➜")
    if submitted_f:
        rowf = pd.DataFrame([{
            "amount": amount, "is_international": is_international, "is_chip": is_chip,
            "merchant_risk": merchant_risk, "past_chargebacks": past_chargebacks
        }])
        probf = fraud_model.predict_proba(rowf)[0,1]
        flag = "Allow" if probf < 0.2 else ("Review" if probf < 0.5 else "Block")
        st.metric("Fraud Probability", f"{probf:.2%}", help=f"AUC≈{fraud_metrics.get('auc','-')}, F1≈{fraud_metrics.get('f1','-')}")
        st.warning(f"Action: **{flag}**" if flag!="Allow" else f"Action: **{flag}**")
        st.caption("Top factors (global importance):")
        topf = feature_contribution(fraud_model, rowf, fraud_feats)
        for feat, imp in topf:
            st.write(f"- {feat}: {imp:.3f}")

st.caption("Demo data/models are synthetic for portability. Replace CSVs and retrain for real use.")
