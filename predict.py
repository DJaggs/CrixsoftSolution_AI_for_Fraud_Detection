"""
predict.py
----------
Command-line tool: score a single transaction for fraud risk using the
trained model.

Example:
    python src/predict.py --distance_from_home 120 --distance_from_last_transaction 80 \
        --ratio_to_median_purchase_price 5.2 --amount 480 --transaction_hour 3 \
        --repeat_retailer 0 --used_chip 0 --used_pin_number 0 --online_order 1
"""

import argparse

import joblib
import pandas as pd

from preprocess import FEATURE_COLUMNS


def parse_args():
    parser = argparse.ArgumentParser(description="Score a transaction for fraud risk")
    for col in FEATURE_COLUMNS:
        parser.add_argument(f"--{col}", type=float, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    model = joblib.load("models/fraud_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    row = pd.DataFrame([[getattr(args, col) for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    row_scaled = scaler.transform(row)

    prob = model.predict_proba(row_scaled)[0, 1]
    label = "FRAUD" if prob >= 0.5 else "LEGIT"

    print(f"Prediction: {label}")
    print(f"Fraud probability: {prob*100:.2f}%")


if __name__ == "__main__":
    main()
