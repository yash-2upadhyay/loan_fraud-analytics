from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
from utils import load_model

loan_model, loan_feats, loan_metrics = load_model("models/loan_rf.pkl")
fraud_model, fraud_feats, fraud_metrics = load_model("models/fraud_rf.pkl")

app = FastAPI(title=" Risk & Fraud API", version="1.0.0")

class LoanRequest(BaseModel):
    income: int = Field(..., ge=50000, le=10000000)
    loan_amount: int = Field(..., ge=50000, le=10000000)
    term_months: int = Field(..., ge=60, le=480)
    interest_rate: float = Field(..., ge=5.0, le=30.0)
    ltv: float = Field(..., ge=10.0, le=95.0)
    credit_score: int = Field(..., ge=300, le=900)
    years_employed: int = Field(..., ge=0, le=50)
    delinq_12m: int = Field(..., ge=0, le=12)

class FraudRequest(BaseModel):
    amount: float = Field(..., ge=1.0, le=1000000.0)
    is_international: int = Field(..., ge=0, le=1)
    is_chip: int = Field(..., ge=0, le=1)
    merchant_risk: int = Field(..., ge=1, le=5)
    past_chargebacks: int = Field(..., ge=0, le=50)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict_loan")
def predict_loan(req: LoanRequest):
    df = pd.DataFrame([req.dict()])
    prob = loan_model.predict_proba(df)[0,1]
    decision = "Approve" if prob < 0.25 else ("Review" if prob < 0.5 else "Reject")
    return {"prob_default": float(prob), "decision": decision, "model_auc": loan_metrics.get("auc")}

@app.post("/predict_fraud")
def predict_fraud(req: FraudRequest):
    df = pd.DataFrame([req.dict()])
    prob = fraud_model.predict_proba(df)[0,1]
    action = "Allow" if prob < 0.2 else ("Review" if prob < 0.5 else "Block")
    return {"prob_fraud": float(prob), "action": action, "model_auc": fraud_metrics.get("auc")}
