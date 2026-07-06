"""
generate_data.py
-----------------
Generates a synthetic, realistic credit-card-transaction dataset for the
fraud detection project. Real fraud datasets (e.g. the Kaggle "Credit Card
Fraud Detection" dataset) can't be redistributed here, so this script
creates data with the same *shape* of problem: heavily imbalanced classes,
and a mix of numeric + behavioral features that genuinely correlate with
fraud, so that the models trained on it behave realistically.

Run:
    python data/generate_data.py

Output:
    data/transactions.csv
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SAMPLES = 50_000
FRAUD_RATE = 0.012  # ~1.2% fraud, similar to real-world imbalance

np.random.seed(RANDOM_STATE)


def generate_dataset(n_samples: int = N_SAMPLES, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    def make_block(n, is_fraud):
        # Fraudulent transactions tend to: happen far from home, be high
        # amount relative to the customer's usual spend, not use chip/PIN,
        # and occur more often as online orders.
        if is_fraud:
            distance_from_home = np.random.exponential(scale=60, size=n)
            distance_from_last_transaction = np.random.exponential(scale=40, size=n)
            ratio_to_median_purchase_price = np.random.exponential(scale=4, size=n) + 1
            amount = np.random.exponential(scale=350, size=n) + 20
            repeat_retailer = np.random.binomial(1, 0.25, size=n)
            used_chip = np.random.binomial(1, 0.10, size=n)
            used_pin_number = np.random.binomial(1, 0.05, size=n)
            online_order = np.random.binomial(1, 0.85, size=n)
        else:
            distance_from_home = np.random.exponential(scale=8, size=n)
            distance_from_last_transaction = np.random.exponential(scale=5, size=n)
            ratio_to_median_purchase_price = np.random.exponential(scale=0.8, size=n) + 0.2
            amount = np.random.exponential(scale=60, size=n) + 5
            repeat_retailer = np.random.binomial(1, 0.75, size=n)
            used_chip = np.random.binomial(1, 0.70, size=n)
            used_pin_number = np.random.binomial(1, 0.45, size=n)
            online_order = np.random.binomial(1, 0.30, size=n)

        hour = np.random.normal(loc=(3 if is_fraud else 14), scale=(6 if is_fraud else 4), size=n)
        hour = np.clip(hour, 0, 23)

        return pd.DataFrame({
            "distance_from_home": distance_from_home,
            "distance_from_last_transaction": distance_from_last_transaction,
            "ratio_to_median_purchase_price": ratio_to_median_purchase_price,
            "amount": amount,
            "transaction_hour": hour,
            "repeat_retailer": repeat_retailer,
            "used_chip": used_chip,
            "used_pin_number": used_pin_number,
            "online_order": online_order,
            "is_fraud": is_fraud,
        })

    fraud_df = make_block(n_fraud, is_fraud=1)
    legit_df = make_block(n_legit, is_fraud=0)

    df = pd.concat([fraud_df, legit_df], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{100000+i}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} transactions -> {out_path}")
    print(f"Fraud cases: {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.2f}%)")
