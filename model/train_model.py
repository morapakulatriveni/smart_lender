"""
train_model.py
---------------
Loads data/loan_data.csv, trains Decision Tree, Random Forest, KNN, and
XGBoost, prints a train/test accuracy comparison, then saves the
best-performing model (by test accuracy) to model/credit_model.pkl
along with the label encoders and the feature column order the
Flask app needs to reproduce predictions.

Run:
    python model/train_model.py
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "loan_data.csv"
MODEL_DIR = BASE_DIR / "model"

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
NUMERIC_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                 "Loan_Amount_Term", "Credit_History"]
FEATURE_COLUMNS = CATEGORICAL_COLS + NUMERIC_COLS
TARGET_COL = "Loan_Status"

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])

    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    num_imputer = SimpleImputer(strategy="median")
    df[NUMERIC_COLS] = num_imputer.fit_transform(df[NUMERIC_COLS])

    return df


def encode(df: pd.DataFrame):
    encoders = {}
    df = df.copy()
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    target_le = LabelEncoder()
    df[TARGET_COL] = target_le.fit_transform(df[TARGET_COL].astype(str))
    encoders[TARGET_COL] = target_le

    return df, encoders


def main():
    print(f"Loading dataset from {DATA_PATH}")
    df = load_and_clean(DATA_PATH)
    df, encoders = encode(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9),
    }

    if HAS_XGBOOST:
        neg, pos = np.bincount(y_train)
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=neg / pos,
            eval_metric="logloss",
            random_state=42,
        )
    else:
        # Falls back to sklearn's gradient boosting when the xgboost
        # package isn't installed (e.g. restricted/offline environments).
        # Install xgboost and re-run for the real thing --
        # `pip install xgboost`.
        print("xgboost not installed -- benchmarking with "
              "GradientBoostingClassifier as a stand-in. "
              "`pip install xgboost` and re-run for the real model.")
        candidates["XGBoost"] = GradientBoostingClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42
        )

    results = []
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        results.append((name, train_acc, test_acc))
        fitted[name] = model

    print("\nModel bench")
    print(f"{'Model':<22}{'Train acc':>12}{'Test acc':>12}")
    for name, train_acc, test_acc in results:
        print(f"{name:<22}{train_acc*100:>11.1f}%{test_acc*100:>11.1f}%")

    best_name, _, best_test_acc = max(results, key=lambda r: r[2])
    best_model = fitted[best_name]
    best_train_acc = [r[1] for r in results if r[0] == best_name][0]
    print(f"\nBest model: {best_name} "
          f"(train {best_train_acc*100:.1f}% / test {best_test_acc*100:.1f}%)")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "credit_model.pkl")
    joblib.dump(encoders, MODEL_DIR / "label_encoders.pkl")
    joblib.dump(FEATURE_COLUMNS, MODEL_DIR / "feature_columns.pkl")
    joblib.dump(
        {"name": best_name, "train_accuracy": best_train_acc, "test_accuracy": best_test_acc},
        MODEL_DIR / "model_meta.pkl",
    )
    print(f"Saved model + encoders to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
