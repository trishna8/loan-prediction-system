from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BALANCED_MODEL_FILE = "balanced_loan_rf_model.pkl"
FEATURES_FILE = "model_features.pkl"
TARGET = "Loan Status"

EDUCATION_MAP = {
    "High School": 0,
    "Associate": 1,
    "Bachelor": 2,
    "Master": 3,
    "Doctorate": 4,
}

NOMINAL_COLS = ["Gender", "Home Onwership", "Loan Intent", "Previous Loan"]
CATEGORIES = {
    "Gender": ["Male", "Female"],
    "Home Onwership": ["RENT", "MORTGAGE", "OWN", "OTHER"],
    "Loan Intent": [
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "PERSONAL",
        "DEBTCONSOLIDATION",
        "HOMEIMPROVEMENT",
    ],
}

INPUT_COLUMNS = [
    "Age",
    "Gender",
    "Education",
    "Employee Experience",
    "Person Income",
    "Home Onwership",
    "Loan Amount",
    "Loan Intent",
    "Loan interest Rate",
    "Credit History",
    "Credit Score",
    "Previous Loan",
]

VALID_RANGES = {
    "Age": (18, 70),
    "Employee Experience": (0, 40),
    "Person Income": (10000, 200000),
    "Loan Amount": (1000, 60000),
    "Loan interest Rate": (5.0, 25.0),
    "Credit History": (0, 30),
    "Credit Score": (300, 850),
}


def _find(filename: str) -> Path:
    here = Path(__file__).resolve().parent
    for folder in (here, here.parent, Path.cwd()):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(filename)


@lru_cache(maxsize=1)
def load_artifacts():
    model = joblib.load(_find(BALANCED_MODEL_FILE))
    features = list(joblib.load(_find(FEATURES_FILE)))
    return model, features


def to_binary_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)

    mapping = {
        "approved": 1,
        "approve": 1,
        "yes": 1,
        "1": 1,
        "denied": 0,
        "rejected": 0,
        "reject": 0,
        "no": 0,
        "0": 0,
    }
    converted = series.astype(str).str.strip().str.lower().map(mapping)
    if converted.isna().any():
        raise ValueError(
            "Could not interpret the 'Loan Status' values as Approved/Denied (1/0)."
        )
    return converted.astype(int)


def encode_applicants(rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=rows.index, columns=features)

    numeric_columns = [
        "Age",
        "Person Income",
        "Employee Experience",
        "Loan Amount",
        "Loan interest Rate",
        "Credit History",
        "Credit Score",
    ]
    for column in numeric_columns:
        out[column] = pd.to_numeric(rows[column], errors="coerce").astype(float)

    out["Education"] = (
        rows["Education"].map(EDUCATION_MAP).fillna(0).astype(float)
    )

    income = pd.to_numeric(rows["Person Income"], errors="coerce").astype(float)
    amount = pd.to_numeric(rows["Loan Amount"], errors="coerce").astype(float)
    if "Loan percentage" in out.columns:
        out["Loan percentage"] = np.where(income > 0, amount / income, 0.0)

    for column, prefix in (
        ("Gender", "Gender_"),
        ("Home Onwership", "Home Onwership_"),
        ("Loan Intent", "Loan Intent_"),
    ):
        values = rows[column].astype(str).str.strip().str.upper()
        for feature in features:
            if feature.startswith(prefix):
                category = feature[len(prefix):].upper()
                out[feature] = (values == category).astype(float)

    if "Previous Loan_Yes" in features:
        out["Previous Loan_Yes"] = (
            rows["Previous Loan"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["yes", "y", "true", "1"])
        ).astype(float)

    return out[features]


def encode_dataset(
    df: pd.DataFrame,
    features: list[str],
):
    enc = df.copy()
    enc["Education"] = enc["Education"].map(EDUCATION_MAP)
    enc = pd.get_dummies(enc, columns=NOMINAL_COLS, drop_first=True)
    y = to_binary_target(enc[TARGET])
    X = enc.drop(columns=[TARGET]).reindex(columns=features, fill_value=0).astype(float)
    return X, y


def predict_applicants(
    rows: pd.DataFrame,
    model,
    features: list[str],
):
    X = encode_applicants(rows, features)
    approved_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(X)[:, approved_index]
    return model.predict(X), probabilities, X
def validate_applicants(rows: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    missing_columns = [column for column in INPUT_COLUMNS if column not in rows.columns]
    if missing_columns:
        return [f"Missing required columns: {', '.join(missing_columns)}"]
    for column in INPUT_COLUMNS:
        if rows[column].isna().any():
            problems.append(f"{column} contains missing values.")
    for column, (low, high) in VALID_RANGES.items():
        numeric = pd.to_numeric(rows[column], errors="coerce")
        invalid = numeric.isna() | (numeric < low) | (numeric > high)
        if invalid.any():
            problems.append(
                f"{column} must be between {low:g} and {high:g}."
            )
    if "Education" in rows:
        invalid = ~rows["Education"].astype(str).str.strip().isin(EDUCATION_MAP)
        if invalid.any():
            problems.append(
                "Education must be one of: "
                + ", ".join(EDUCATION_MAP.keys())
                + "."
            )
    categorical_rules = {
        "Gender": CATEGORIES["Gender"],
        "Home Onwership": CATEGORIES["Home Onwership"],
        "Loan Intent": CATEGORIES["Loan Intent"],
    }
    for column, allowed in categorical_rules.items():
        values = rows[column].astype(str).str.strip().str.upper()
        allowed_upper = [value.upper() for value in allowed]
        invalid = ~values.isin(allowed_upper)
        if invalid.any():
            problems.append(f"{column} must be one of: {', '.join(allowed)}.")
    if "Previous Loan" in rows:
        values = rows["Previous Loan"].astype(str).str.strip().str.lower()
        invalid = ~values.isin(["yes", "no", "y", "n", "true", "false", "1", "0"])
        if invalid.any():
            problems.append("Previous Loan must be Yes or No.")
    return problems
