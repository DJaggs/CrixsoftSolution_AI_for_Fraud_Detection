"""
train_model.py
--------------
Trains and compares two models for fraud detection:
  1. Logistic Regression (fast, interpretable baseline)
  2. Random Forest (usually stronger on this kind of tabular data)

Because fraud is rare (~1% of transactions), plain accuracy is misleading -
a model that always predicts "not fraud" would score ~99% accuracy while
being useless. So we:
  - Use SMOTE to oversample the minority (fraud) class in the *training*
    set only (never touch the test set, to keep evaluation honest).
  - Judge models on Precision, Recall, F1, and ROC-AUC instead of accuracy.

Run:
    python src/train_model.py
"""

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

from preprocess import FEATURE_COLUMNS, fit_scaler, load_data, split_data

RANDOM_STATE = 42


def train_and_evaluate(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probs)
    print(f"\n===== {name} =====")
    print(classification_report(y_test, preds, target_names=["Legit", "Fraud"]))
    print(f"ROC-AUC: {auc:.4f}")
    return model, auc


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    scaler = fit_scaler(X_train)
    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=FEATURE_COLUMNS)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS)

    # Balance the training set only
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
    print(f"Training set after SMOTE: {X_train_bal.shape[0]:,} rows "
          f"({y_train_bal.mean()*100:.1f}% fraud)")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    results = {}
    for name, model in models.items():
        trained_model, auc = train_and_evaluate(
            name, model, X_train_bal, y_train_bal, X_test_scaled, y_test
        )
        results[name] = (trained_model, auc)

    best_name = max(results, key=lambda k: results[k][1])
    best_model, best_auc = results[best_name]
    print(f"\nBest model: {best_name} (ROC-AUC = {best_auc:.4f})")

    joblib.dump(best_model, "models/fraud_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Saved -> models/fraud_model.pkl, models/scaler.pkl")


if __name__ == "__main__":
    main()
