"""
generate_dataset.py
--------------------
Creates a synthetic loan-applicant dataset that mirrors the classic
"Loan Prediction" schema (Gender, Married, Dependents, Education,
Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount,
Loan_Amount_Term, Credit_History, Property_Area, Loan_Status).

Swap this out for a real dataset by dropping your own CSV at
data/loan_data.csv with the same column names -- train_model.py
doesn't care where the data came from.

Run:
    python model/generate_dataset.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 700

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "loan_data.csv"


def generate():
    gender = RNG.choice(["Male", "Female"], size=N, p=[0.78, 0.22])
    married = RNG.choice(["Yes", "No"], size=N, p=[0.65, 0.35])
    dependents = RNG.choice(["0", "1", "2", "3+"], size=N, p=[0.58, 0.17, 0.17, 0.08])
    education = RNG.choice(["Graduate", "Not Graduate"], size=N, p=[0.78, 0.22])
    self_employed = RNG.choice(["No", "Yes"], size=N, p=[0.86, 0.14])

    applicant_income = RNG.gamma(shape=3.2, scale=1800, size=N).round(0) + 1500
    coapplicant_income = np.where(
        married == "Yes",
        RNG.gamma(shape=2.0, scale=900, size=N).round(0),
        0,
    )

    loan_amount = (
        (applicant_income + coapplicant_income) / 45
        + RNG.normal(0, 25, size=N)
    ).clip(9, 700).round(0)

    loan_amount_term = RNG.choice(
        [360, 180, 120, 60, 300, 84, 12],
        size=N,
        p=[0.72, 0.09, 0.05, 0.03, 0.06, 0.03, 0.02],
    )

    credit_history = RNG.choice([1, 0], size=N, p=[0.84, 0.16])
    property_area = RNG.choice(["Urban", "Semiurban", "Rural"], size=N, p=[0.38, 0.38, 0.24])

    # ---- latent approval score: ties the label to realistic underwriting signal ----
    income_total = applicant_income + coapplicant_income
    debt_to_income = loan_amount * 1000 / (income_total + 1)

    score = (
        4.2 * (credit_history - 0.5)
        - 1.3 * (debt_to_income > 6)
        + 0.35 * (education == "Graduate")
        + 0.30 * (self_employed == "No")
        + 0.20 * (property_area == "Semiurban")
        - 0.20 * (dependents == "3+")
        + RNG.normal(0, 0.5, size=N)
    )
    approve_prob = 1 / (1 + np.exp(-score))
    loan_status = np.where(RNG.random(N) < approve_prob, "Y", "N")

    df = pd.DataFrame({
        "Loan_ID": [f"LP{100000 + i}" for i in range(N)],
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income.astype(int),
        "CoapplicantIncome": coapplicant_income.astype(int),
        "LoanAmount": loan_amount.astype(int),
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "Loan_Status": loan_status,
    })

    # sprinkle a few realistic missing values, like the real Kaggle dataset has
    for col, frac in [("Gender", .02), ("Dependents", .02), ("Self_Employed", .05),
                       ("LoanAmount", .03), ("Loan_Amount_Term", .02), ("Credit_History", .08)]:
        idx = RNG.choice(df.index, size=int(N * frac), replace=False)
        df.loc[idx, col] = np.nan

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUT_PATH}")


if __name__ == "__main__":
    generate()
