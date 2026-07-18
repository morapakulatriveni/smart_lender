"""
app.py
------
Smart Lender -- Flask front door for the credit-risk model.

Routes:
    GET  /         home page
    GET  /predict  applicant intake form
    POST /submit   runs the form through the saved model, shows the verdict

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the trained model bundle once, at startup.
# ---------------------------------------------------------------------------
try:
    model = joblib.load(MODEL_DIR / "credit_model.pkl")
    encoders = joblib.load(MODEL_DIR / "label_encoders.pkl")
    feature_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")
    model_meta = joblib.load(MODEL_DIR / "model_meta.pkl")
    MODEL_READY = True
except FileNotFoundError:
    # No trained model yet -- the app still runs so you can see the pages,
    # but /submit will explain how to fix it instead of crashing.
    model = encoders = feature_columns = model_meta = None
    MODEL_READY = False

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
NUMERIC_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                 "Loan_Amount_Term", "Credit_History"]

# Form field name -> dataset column name
FIELD_MAP = {
    "gender": "Gender",
    "married": "Married",
    "dependents": "Dependents",
    "education": "Education",
    "self_employed": "Self_Employed",
    "applicant_income": "ApplicantIncome",
    "coapplicant_income": "CoapplicantIncome",
    "loan_amount": "LoanAmount",
    "loan_amount_term": "Loan_Amount_Term",
    "credit_history": "Credit_History",
    "property_area": "Property_Area",
}


def build_feature_vector(form) -> pd.DataFrame:
    """Turn the submitted form into a model-ready row, in the exact
    column order the model was trained on."""
    row = {}
    for field_name, col_name in FIELD_MAP.items():
        raw = form.get(field_name, "")
        if col_name in CATEGORICAL_COLS:
            le = encoders[col_name]
            # Unseen category -> fall back to the most common training value
            value = raw if raw in le.classes_ else le.classes_[0]
            row[col_name] = le.transform([value])[0]
        else:
            try:
                row[col_name] = float(raw)
            except (TypeError, ValueError):
                row[col_name] = 0.0

    return pd.DataFrame([[row[c] for c in feature_columns]], columns=feature_columns)


@app.route("/")
def home():
    return render_template("home.html", model_meta=model_meta)


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.route("/submit", methods=["POST"])
def submit():
    if not request.form:
        return redirect(url_for("predict"))

    applicant = {label: request.form.get(field, "")
                 for field, label in FIELD_MAP.items()}

    if not MODEL_READY:
        return render_template(
            "submit.html",
            model_ready=False,
            applicant=applicant,
        )

    X = build_feature_vector(request.form)
    pred_encoded = model.predict(X)[0]
    target_le = encoders["Loan_Status"]
    prediction = target_le.inverse_transform([pred_encoded])[0]  # 'Y' or 'N'

    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        confidence = round(float(np.max(proba)) * 100, 1)

    return render_template(
        "submit.html",
        model_ready=True,
        prediction=prediction,
        confidence=confidence,
        applicant=applicant,
        model_name=model_meta["name"] if model_meta else "model",
    )


if __name__ == "__main__":
    app.run(debug=True)
