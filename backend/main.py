import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "balanced_loan_rf_model.pkl"
FEATURES_PATH = BASE_DIR / "model_features.pkl"

app = FastAPI(title="Loan Eligibility Prediction API", version="1.0.0")

# Set FRONTEND_URL in Render to your deployed Vercel URL.
# During local development, localhost origins are also allowed.
allowed_origins = [
    os.getenv("FRONTEND_URL", "http://localhost:5173"),
    "http://localhost:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(set(allowed_origins)),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
model_features = None


@app.on_event("startup")
def load_artifacts():
    global model, model_features
    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        raise RuntimeError(
            "Model files are missing. Add balanced_loan_rf_model.pkl and "
            "model_features.pkl to the backend folder."
        )
    model = joblib.load(MODEL_PATH)
    model_features = joblib.load(FEATURES_PATH)


class Applicant(BaseModel):
    age: int = Field(ge=18, le=100)
    gender: Literal["Male", "Female"]
    education: Literal["High School", "Associate", "Bachelor", "Master", "Doctorate"]
    person_income: float = Field(gt=0)
    employee_experience: float = Field(ge=0)
    home_ownership: str
    loan_amount: float = Field(gt=0)
    loan_intent: str
    loan_interest_rate: float = Field(ge=0)
    credit_history: float = Field(ge=0)
    credit_score: float = Field(ge=0, le=850)
    previous_loan: Literal["Yes", "No"]


EDUCATION_MAPPING = {
    "High School": 0, "Associate": 1, "Bachelor": 2,
    "Master": 3, "Doctorate": 4,
}

# These options should match the category spellings in the training CSV.
OPTIONS = {
    "gender": ["Female", "Male"],
    "education": list(EDUCATION_MAPPING.keys()),
    "home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
    "loan_intent": [
        "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
        "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"
    ],
    "previous_loan": ["No", "Yes"],
}


def build_model_row(a: Applicant) -> pd.DataFrame:
    row = pd.DataFrame(0, index=[0], columns=model_features)

    numeric_values = {
        "Age": a.age,
        "Person Income": a.person_income,
        "Employee Experience": a.employee_experience,
        "Loan Amount": a.loan_amount,
        "Loan interest Rate": a.loan_interest_rate,
        "Loan percentage": a.loan_amount / a.person_income,
        "Credit History": a.credit_history,
        "Credit Score": a.credit_score,
        "Education": EDUCATION_MAPPING[a.education],
    }
    for column, value in numeric_values.items():
        if column in row.columns:
            row.loc[0, column] = value

    # The original training script used get_dummies(drop_first=True).
    # Only set a dummy column when that exact encoded column exists.
    dummy_values = {
        f"Gender_{a.gender.lower()}": 1,
        f"Home Onwership_{a.home_ownership}": 1,
        f"Home Ownership_{a.home_ownership}": 1,
        f"Loan Intent_{a.loan_intent}": 1,
        "Previous Loan_Yes": 1 if a.previous_loan == "Yes" else 0,
    }
    for column, value in dummy_values.items():
        if column in row.columns:
            row.loc[0, column] = value

    return row.apply(pd.to_numeric, errors="coerce").fillna(0)


@app.get("/")
def root():
    return {"message": "Loan Eligibility Prediction API is running."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/metadata")
def metadata():
    if model_features is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {"features": model_features, "options": OPTIONS}


@app.post("/predict")
def predict(applicant: Applicant):
    if model is None or model_features is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    try:
        row = build_model_row(applicant)
        prediction = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        classes = list(model.classes_)
        approval_probability = float(probabilities[classes.index(1)])
        rejection_probability = float(probabilities[classes.index(0)])
        return {
            "prediction": prediction,
            "status": "Approved" if prediction == 1 else "Rejected",
            "approval_probability": approval_probability,
            "rejection_probability": rejection_probability,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
