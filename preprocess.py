"""
preprocess.py
-------------
Shared preprocessing helpers: loading data, train/test splitting, scaling.
Keeping this logic in one place means train_model.py and predict.py always
transform features the exact same way.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "amount",
    "transaction_hour",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]
TARGET_COLUMN = "is_fraud"


def load_data(path: str = "data/transactions.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler
