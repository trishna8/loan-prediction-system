"""
Loan Eligibility Prediction Dashboard  (balanced model)
-------------------------------------------------------
Every prediction and metric in this dashboard comes from the Random Forest that was
trained on the SMOTENC-balanced training set and saved by loan.py:

    balanced_loan_rf_model.pkl   (the trained model)
    model_features.pkl           (the exact input columns the model expects)

The model is only LOADED here, never retrained, and no unbalanced model is used.

Run:
    python -m pip install -r requirements.txt
    streamlit run loan_dashboard.py

Optional: place loan_data_new.csv next to this file (or upload it in the sidebar) to
enable the dataset pages and the test-set evaluation. Predictions work without it.
Target column: Loan Status (0 = Denied, 1 = Approved).
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split

import loan_core as core   # backend: model loading, validation, encoding, prediction

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Loan Eligibility Prediction", page_icon="🏦", layout="wide")

DATA_FILE = Path(__file__).with_name("loan_data_new.csv")
TARGET = core.TARGET
TEST_SIZE, SEED = 0.20, 42   # same split as loan.py, so the test rows were never seen in training
R = core.VALID_RANGES

GREEN, RED, BLUE, GREY = "#1D9E75", "#D85A30", "#378ADD", "#888780"

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1250px;}
      .decision {border-radius: 14px; padding: 1.3rem 1.5rem; border: 1px solid rgba(128,128,128,.25);}
      .decision h2 {margin: 0 0 .2rem 0;}
      .decision p {margin: 0; opacity: .8;}
      .ok  {background: rgba(29,158,117,.12); border-color: rgba(29,158,117,.5);}
      .bad {background: rgba(216,90,48,.12);  border-color: rgba(216,90,48,.5);}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Load the balanced model (the only model this app can use)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading balanced model…")
def load_artifacts():
    return core.load_artifacts()


try:
    model, FEATURES = load_artifacts()
except FileNotFoundError as exc:
    st.error(
        f"Could not find `{exc}`. Place `{core.BALANCED_MODEL_FILE}` and `{core.FEATURES_FILE}` "
        "in the same folder as `loan_dashboard.py`."
    )
    st.stop()

APPROVED_IDX = list(model.classes_).index(1)


def predict(rows: pd.DataFrame):
    return core.predict_applicants(rows, model, FEATURES)


# ----------------------------------------------------------------------------
# Dataset (optional) and test-set evaluation of the saved balanced model
# ----------------------------------------------------------------------------
@st.cache_data
def read_csv_cached(path: str, _modified_time: float):
    return pd.read_csv(path)


def get_dataset():
    if DATA_FILE.exists():
        return read_csv_cached(str(DATA_FILE), DATA_FILE.stat().st_mtime), DATA_FILE.name
    uploaded = st.sidebar.file_uploader("Upload loan_data_new.csv (optional)", type="csv")
    if uploaded is not None:
        return pd.read_csv(uploaded), uploaded.name
    return None, None


@st.cache_data(show_spinner="Evaluating the balanced model on the held-out test set…")
def evaluate(_model, data: pd.DataFrame):
    X, y = core.encode_dataset(data.dropna(subset=[TARGET]), FEATURES)
    _, X_test, _, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    pred = _model.predict(X_test)
    proba = _model.predict_proba(X_test)[:, APPROVED_IDX]
    fpr, tpr, _ = roc_curve(y_test, proba)
    return {
        "n_test": len(y_test),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "auc": roc_auc_score(y_test, proba),
        "matrix": confusion_matrix(y_test, pred, labels=[0, 1]),
        "report": classification_report(y_test, pred, target_names=["Denied (0)", "Approved (1)"], zero_division=0),
        "fpr": fpr, "tpr": tpr,
    }


def require_columns(df: pd.DataFrame):
    needed = [TARGET, "Education"] + core.NOMINAL_COLS
    missing = [c for c in needed if c not in df.columns]
    if missing:
        st.error(f"The dataset is missing expected columns: {', '.join(missing)}")
        st.stop()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.title("🏦 Loan Eligibility Prediction System")
st.caption("Machine learning dashboard powered by a Random Forest trained on a balanced (SMOTENC) dataset")

with st.sidebar:
    st.header("Navigate")
    page = st.radio("Page", ["Overview", "Dataset Analysis", "Model Performance",
                             "Predict Loan", "Batch Scoring"], label_visibility="collapsed")
    st.divider()
    st.header("Dashboard settings")
    st.success(f"Balanced model loaded\n\n`{core.BALANCED_MODEL_FILE}`")
    st.caption("The model is loaded from disk, not retrained, so it always matches what loan.py produced.")
    data, data_name = get_dataset()
    if data is not None:
        st.caption(f"Dataset: `{data_name}` ({len(data):,} rows)")
    if st.button("Refresh dataset and model"):
        st.cache_data.clear()
        st.cache_resource.clear()
        core.load_artifacts.cache_clear()
        st.rerun()

metrics = None
if data is not None:
    require_columns(data)
    try:
        metrics = evaluate(model, data)
    except Exception as exc:
        st.error(f"Could not evaluate the model on this dataset: {exc}")
        st.stop()

NEEDS_DATA = ("Add **loan_data_new.csv** next to `loan_dashboard.py` (or upload it in the sidebar) "
              "to see this section. Loan prediction works without it.")

# ----------------------------------------------------------------------------
# Page: Overview
# ----------------------------------------------------------------------------
if page == "Overview":
    st.header("System Overview")
    if data is None:
        st.info(NEEDS_DATA)
        c1, c2, c3 = st.columns(3)
        c1.metric("Model", "Random Forest")
        c2.metric("Decision trees", model.n_estimators)
        c3.metric("Input features", len(FEATURES))
    else:
        y_all = core.to_binary_target(data[TARGET].dropna())
        total, approved = len(data), int((y_all == 1).sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total applications", f"{total:,}")
        c2.metric("Approved", f"{approved:,}")
        c3.metric("Denied", f"{int((y_all == 0).sum()):,}")
        c4.metric("Test accuracy", f"{metrics['accuracy']:.1%}")

        left, right = st.columns(2)
        with left:
            st.subheader("Loan status distribution")
            dist = y_all.map({1: "Approved", 0: "Denied"}).value_counts().rename_axis("Loan Status").reset_index(name="Applications")
            fig = px.pie(dist, names="Loan Status", values="Applications", hole=0.4,
                         color="Loan Status", color_discrete_map={"Approved": GREEN, "Denied": RED})
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("Model information")
            st.write("**Model:** Random Forest classifier")
            st.write(f"**Training data:** balanced with SMOTENC (training split only)")
            st.write(f"**Decision trees:** {model.n_estimators}")
            st.write(f"**Input features:** {len(FEATURES)}")
            st.write(f"**Test rows (never seen in training):** {metrics['n_test']:,}")
            st.write(f"**Missing values in dataset:** {int(data.isna().sum().sum())}")
        st.subheader("Dataset preview")
        st.dataframe(data.head(10), width="stretch")

# ----------------------------------------------------------------------------
# Page: Dataset Analysis
# ----------------------------------------------------------------------------
elif page == "Dataset Analysis":
    st.header("Dataset Analysis")
    if data is None:
        st.info(NEEDS_DATA)
        st.stop()
    st.subheader("Missing values")
    missing = data.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        st.success("No missing values were found in the dataset.")
    else:
        st.dataframe(missing.rename("Missing values").reset_index(names="Column"), width="stretch")

    view = data.dropna(subset=[TARGET]).copy()
    view["Outcome"] = core.to_binary_target(view[TARGET]).map({1: "Approved", 0: "Denied"})
    numeric_cols = [c for c in view.select_dtypes(include="number").columns if c != TARGET]
    categorical_cols = view.select_dtypes(include=["object", "category", "bool"]).columns.difference(["Outcome"]).tolist()

    st.subheader("Feature distribution by outcome")
    selected = st.selectbox("Choose a feature", numeric_cols + categorical_cols)
    cmap = {"Approved": GREEN, "Denied": RED}
    if selected in numeric_cols:
        fig = px.histogram(view, x=selected, color="Outcome", nbins=40, barmode="overlay", opacity=0.65,
                           color_discrete_map=cmap, title=f"Distribution of {selected}")
    else:
        fig = px.histogram(view, x=selected, color="Outcome", barmode="group",
                           color_discrete_map=cmap, title=f"{selected} by outcome")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Correlation heatmap (numerical features)")
    corr = view[numeric_cols + [TARGET]].corr(numeric_only=True)
    st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                              zmin=-1, zmax=1, title="Feature correlation"), width="stretch")

# ----------------------------------------------------------------------------
# Page: Model Performance
# ----------------------------------------------------------------------------
elif page == "Model Performance":
    st.header("Balanced Random Forest Performance")

    if metrics is None:
        st.info(NEEDS_DATA.replace("this section", "test-set metrics"))
    else:
        st.caption(f"Metrics are calculated on the held-out {TEST_SIZE:.0%} test set "
                   f"({metrics['n_test']:,} applications), which was not oversampled and was not used for training.")
        a, b, c, d, e = st.columns(5)
        a.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        b.metric("Precision", f"{metrics['precision']:.2%}")
        c.metric("Recall", f"{metrics['recall']:.2%}")
        d.metric("F1-score", f"{metrics['f1']:.2%}")
        e.metric("ROC AUC", f"{metrics['auc']:.3f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            labels = ["Denied (0)", "Approved (1)"]
            cm_df = pd.DataFrame(metrics["matrix"], index=[f"Actual {x}" for x in labels],
                                 columns=[f"Predicted {x}" for x in labels])
            st.plotly_chart(px.imshow(cm_df, text_auto=True, aspect="auto", color_continuous_scale="Blues"),
                            width="stretch")
        with right:
            st.subheader("ROC curve")
            roc = go.Figure()
            roc.add_trace(go.Scatter(x=metrics["fpr"], y=metrics["tpr"], mode="lines",
                                     line=dict(color=BLUE, width=3), name=f"AUC = {metrics['auc']:.3f}"))
            roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash"),
                                     name="Chance"))
            roc.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate",
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(roc, width="stretch")

        st.subheader("Classification report")
        st.code(metrics["report"])

    st.subheader("Feature importance")
    imp = pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_})
    imp = imp.sort_values("Importance", ascending=False).head(15).sort_values("Importance")
    st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h",
                           title="Top 15 important features", color_discrete_sequence=[BLUE]),
                    width="stretch")

# ----------------------------------------------------------------------------
# Page: Predict Loan
# ----------------------------------------------------------------------------
elif page == "Predict Loan":
    st.header("Predict Loan Eligibility")
    st.write("Enter the applicant's information and select **Predict eligibility**.")
    st.caption("This is an estimate from the balanced model, not a final lending decision.")

    def num(label, key, step=None, as_float=False):
        """Required number input; starts empty and is checked before prediction."""
        low, high = R[key]
        if as_float:
            low, high = float(low), float(high)
        return st.number_input(
            label,
            min_value=low,
            max_value=high,
            value=None,
            step=step,
            placeholder="Please enter a value",
        )

    with st.form("loan_prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = num("Age", "Age", 1)
            gender = st.selectbox("Gender", ["Male", "Female"], index=None, placeholder="Please select")
            education = st.selectbox("Education level", list(core.EDUCATION_MAP), index=None, placeholder="Please select")
            experience = num("Years of work experience", "Employee Experience", 1)
            income_low, income_high = R["Person Income"]
            income = st.slider(
                "Annual income ($)", min_value=int(income_low), max_value=int(income_high),
                value=62000, step=1000,
                help="Select an annual income between $10,000 and $200,000. Confirm your selection below."
            )
            income_confirmed = st.checkbox("Confirm annual income")
            home = st.selectbox("Home ownership", core.CATEGORIES["Home Onwership"], index=None, placeholder="Please select")
        with c2:
            amount_low, amount_high = R["Loan Amount"]
            amount = st.slider(
                "Requested loan amount ($)", min_value=int(amount_low), max_value=int(amount_high),
                value=15000, step=500,
                help="Select a loan amount between $1,000 and $60,000. Confirm your selection below."
            )
            amount_confirmed = st.checkbox("Confirm loan amount")
            intent = st.selectbox("Loan purpose", core.CATEGORIES["Loan Intent"], index=None, placeholder="Please select")
            rate = num("Loan interest rate (%)", "Loan interest Rate", 0.1, True)
            credit_hist = num("Credit history length (years)", "Credit History", 1)
            score_low, score_high = R["Credit Score"]
            fico = st.slider(
                "FICO credit score", min_value=int(score_low), max_value=int(score_high),
                value=710, step=1,
                help="Select a credit score between 300 and 850. Confirm your selection below."
            )
            fico_confirmed = st.checkbox("Confirm credit score")
            prev_default = st.selectbox("Defaulted on a previous loan?", ["No", "Yes"], index=None, placeholder="Please select")
        submitted = st.form_submit_button("Predict eligibility", type="primary")

    if submitted:
        applicant_input = {
            "Age": age, "Gender": gender, "Education": education, "Employee Experience": experience,
            "Person Income": income if income_confirmed else None,
            "Home Onwership": home, "Loan Amount": amount if amount_confirmed else None,
            "Loan Intent": intent, "Loan interest Rate": rate, "Credit History": credit_hist,
            "Credit Score": fico if fico_confirmed else None, "Previous Loan": prev_default,
        }
        missing = [name for name, value in applicant_input.items() if value is None]
        if missing:
            st.session_state.pop("applicant", None)
            st.error("Please enter or select a value for every field before predicting. Missing: " + ", ".join(missing))
        else:
            problems = core.validate_applicants(pd.DataFrame([applicant_input]))
            if problems:
                st.session_state.pop("applicant", None)
                for problem in problems:
                    st.error(problem)
            else:
                st.session_state["applicant"] = applicant_input

    applicant = st.session_state.get("applicant")
    if applicant:
        pred, p_arr, X_single = predict(pd.DataFrame([applicant]))
        approved, p = int(pred[0]) == 1, float(p_arr[0])
        lti = applicant["Loan Amount"] / applicant["Person Income"] if applicant["Person Income"] > 0 else 0.0

        left, right = st.columns([1.1, 1])
        with left:
            cls = "ok" if approved else "bad"
            conf = (p if approved else 1 - p) * 100
            st.markdown(
                f"""<div class="decision {cls}"><h2>{'Loan Approved ✅' if approved else 'Loan Denied ❌'}</h2>
                    <p>Model confidence in this decision: <b>{conf:.1f}%</b></p></div>""",
                unsafe_allow_html=True,
            )
            st.write("")
            m1, m2 = st.columns(2)
            m1.metric("Estimated approval probability", f"{p:.1%}")
            m2.metric("Loan-to-income ratio", f"{lti:.1%}")
            with st.expander("Encoded model input (what the model actually sees)"):
                st.dataframe(X_single.T.rename(columns={X_single.index[0]: "value"}), width="stretch")
        with right:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 42}},
                title={"text": "Probability of approval"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": GREEN if approved else RED},
                       "steps": [{"range": [0, 50], "color": "rgba(216,90,48,.15)"},
                                 {"range": [50, 100], "color": "rgba(29,158,117,.15)"}],
                       "threshold": {"line": {"color": GREY, "width": 3}, "value": 50}}))
            gauge.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
            st.plotly_chart(gauge, width="stretch")

        st.subheader("What-if: change one input")
        sweeps = {
            "Credit Score": np.arange(300, 851, 10), "Person Income": np.arange(10000, 200001, 5000),
            "Loan Amount": np.arange(1000, 60001, 1000), "Loan interest Rate": np.round(np.arange(5, 25.1, 0.5), 1),
            "Credit History": np.arange(0, 31, 1), "Age": np.arange(18, 71, 1),
            "Employee Experience": np.arange(0, 41, 1),
        }
        var = st.selectbox("Variable to vary", list(sweeps))
        grid = sweeps[var]
        _, p_sweep, _ = predict(pd.DataFrame([{**applicant, var: v} for v in grid]))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grid, y=p_sweep * 100, mode="lines", line=dict(color=BLUE, width=3), name="P(Approved)"))
        fig.add_hline(y=50, line_dash="dash", line_color=GREY)
        fig.add_trace(go.Scatter(x=[applicant[var]], y=[p * 100], mode="markers", name="This applicant",
                                 marker=dict(size=13, color=GREEN if approved else RED)))
        fig.update_layout(height=380, xaxis_title=var, yaxis_title="Probability of approval (%)",
                          yaxis=dict(range=[0, 100]), margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Please use this result as decision support only and verify applicant details before any real lending decision.")

# ----------------------------------------------------------------------------
# Page: Batch Scoring
# ----------------------------------------------------------------------------
elif page == "Batch Scoring":
    st.header("Batch Scoring")
    st.write("Upload a CSV of applicants to score them all with the balanced model.")
    cols = core.INPUT_COLUMNS
    template = pd.DataFrame([{
        "Age": 28, "Gender": "male", "Education": "Bachelor", "Employee Experience": 4,
        "Person Income": 62000, "Home Onwership": "RENT", "Loan Amount": 15000, "Loan Intent": "EDUCATION",
        "Loan interest Rate": 10.5, "Credit History": 3, "Credit Score": 710, "Previous Loan": "No"}])[cols]
    st.download_button("Download CSV template", template.to_csv(index=False), "applicants_template.csv", "text/csv")
    st.caption("`Loan percentage` is calculated automatically. `Previous Loan` is Yes/No and `Gender` is male/female. "
               "Every row is validated first, and the file is rejected if any value is missing, out of range or unknown.")

    up = st.file_uploader("Applicants CSV", type="csv", key="batch_upload")
    if up is not None:
        raw = pd.read_csv(up)
        problems = core.validate_applicants(raw)
        if problems:
            st.error("The file could not be scored. Please correct these problems and upload it again:")
            for problem in problems:
                st.write(f"- {problem}")
        else:
            bp, bprob, _ = predict(raw)
            result = raw.copy()
            result["Decision"] = np.where(bp == 1, "Approved", "Denied")
            result["P(Approved)"] = np.round(bprob, 4)
            a, b, c = st.columns(3)
            a.metric("Applicants scored", len(result))
            b.metric("Approved", int((bp == 1).sum()))
            c.metric("Approval rate", f"{(bp == 1).mean():.1%}")
            st.dataframe(result, width="stretch", hide_index=True)
            st.download_button("Download results (CSV)", result.to_csv(index=False), "batch_predictions.csv", "text/csv")
