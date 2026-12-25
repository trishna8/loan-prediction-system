import { useState } from "react";
import { Activity, BadgeCheck, Banknote, BrainCircuit, ChartNoAxesCombined, CircleAlert, LoaderCircle } from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const initial = {
  age: 28, gender: "Male", education: "Bachelor", person_income: 62000,
  employee_experience: 4, home_ownership: "RENT", loan_amount: 15000,
  loan_intent: "EDUCATION", loan_interest_rate: 10.5, credit_history: 3,
  credit_score: 710, previous_loan: "No"
};

const fields = [
  ["age", "Age", "number"], ["gender", "Gender", "select", ["Female", "Male"]],
  ["education", "Education", "select", ["High School", "Associate", "Bachelor", "Master", "Doctorate"]],
  ["person_income", "Annual income", "number"], ["employee_experience", "Employment experience (years)", "number"],
  ["home_ownership", "Home ownership", "select", ["RENT", "OWN", "MORTGAGE", "OTHER"]],
  ["loan_amount", "Loan amount", "number"], ["loan_intent", "Loan purpose", "select", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]],
  ["loan_interest_rate", "Loan interest rate (%)", "number"], ["credit_history", "Credit history (years)", "number"],
  ["credit_score", "Credit score", "number"], ["previous_loan", "Previous loan default", "select", ["No", "Yes"]]
];

export default function App() {
  const [form, setForm] = useState(initial);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function update(key, value) {
    setForm(prev => ({ ...prev, [key]: value }));
  }

  async function submit(e) {
    e.preventDefault();
    setLoading(true); setError(""); setResult(null);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...form,
          age: Number(form.age),
          person_income: Number(form.person_income),
          employee_experience: Number(form.employee_experience),
          loan_amount: Number(form.loan_amount),
          loan_interest_rate: Number(form.loan_interest_rate),
          credit_history: Number(form.credit_history),
          credit_score: Number(form.credit_score)
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediction request failed.");
      setResult(data);
    } catch (err) {
      setError(`${err.message} Check that the Render backend is deployed and VITE_API_URL is correct.`);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <header className="topbar">
        <div className="brand"><div className="brand-icon"><Banknote size={22}/></div><span>LoanWise</span></div>
        <span className="tag"><Activity size={14}/> ML-powered assessment</span>
      </header>

      <section className="hero">
        <div className="eyebrow"><BrainCircuit size={16}/> LOAN ELIGIBILITY PREDICTION SYSTEM</div>
        <h1>Smarter insights for<br/><em>loan eligibility.</em></h1>
        <p>Enter applicant details to receive a prediction from the Random Forest model trained using SMOTENC-balanced data.</p>
      </section>

      <section className="layout">
        <form className="panel form-panel" onSubmit={submit}>
          <div className="panel-heading">
            <div><h2>Applicant information</h2><p>Complete the fields below to run a prediction.</p></div>
            <span className="step">01 / DETAILS</span>
          </div>
          <div className="fields">
            {fields.map(([key, label, type, options]) => (
              <label className="field" key={key}>
                <span>{label}</span>
                {type === "select" ? (
                  <select value={form[key]} onChange={e => update(key, e.target.value)}>
                    {options.map(option => <option key={option}>{option}</option>)}
                  </select>
                ) : (
                  <input type="number" required min={key === "age" ? 18 : 0} step="any"
                    value={form[key]} onChange={e => update(key, e.target.value)}/>
                )}
              </label>
            ))}
          </div>
          <button className="submit" disabled={loading}>
            {loading ? <><LoaderCircle className="spin" size={18}/> Processing...</> : <><ChartNoAxesCombined size={18}/> Predict eligibility</>}
          </button>
          <p className="privacy">Predictions are decision-support estimates, not a final lending decision.</p>
        </form>

        <aside className="right-column">
          <div className="panel result-panel">
            <div className="result-icon"><BadgeCheck size={23}/></div>
            <span className="step">02 / PREDICTION</span>
            <h2>Your result</h2>
            {!result && !error && <p className="placeholder">Your prediction and probability breakdown will appear here after you submit the applicant details.</p>}
            {error && <div className="error"><CircleAlert size={18}/><span>{error}</span></div>}
            {result && <>
              <div className={`status ${result.prediction === 1 ? "approved" : "rejected"}`}>{result.status}</div>
              <p className="result-description">Predicted loan status</p>
              <div className="probability">
                <div><span>Approval probability</span><strong>{(result.approval_probability * 100).toFixed(1)}%</strong></div>
                <div className="track"><i style={{width: `${result.approval_probability * 100}%`}}/></div>
              </div>
              <div className="probability">
                <div><span>Rejection probability</span><strong>{(result.rejection_probability * 100).toFixed(1)}%</strong></div>
                <div className="track"><i className="reject-bar" style={{width: `${result.rejection_probability * 100}%`}}/></div>
              </div>
            </>}
          </div>
          <div className="note"><BrainCircuit size={19}/><div><b>About this model</b><p>Random Forest classifier trained with SMOTENC applied only to the training data. Evaluation uses the original, untouched test data.</p></div></div>
        </aside>
      </section>
      <footer>LoanWise · Academic machine learning project</footer>
    </main>
  );
}
