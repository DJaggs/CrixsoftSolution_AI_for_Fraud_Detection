"""
evaluate.py
-----------
Loads the saved model + scaler, re-runs it on a held-out test split, and
saves a confusion matrix and ROC curve as images in outputs/ so they can be
dropped straight into the README or a submission video.

Run:
    python src/evaluate.py
"""

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from preprocess import FEATURE_COLUMNS, load_data, split_data
import pandas as pd


def main():
    model = joblib.load("models/fraud_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    df = load_data()
    _, X_test, _, y_test = split_data(df)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test_scaled, y_test, display_labels=["Legit", "Fraud"],
        cmap="Reds", ax=ax
    )
    ax.set_title("Confusion Matrix - Fraud Detection")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    print("Saved -> outputs/confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test_scaled, y_test, ax=ax)
    ax.set_title("ROC Curve - Fraud Detection")
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=150)
    print("Saved -> outputs/roc_curve.png")


if __name__ == "__main__":
    main()
