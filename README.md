# AI for Fraud Detection

A machine learning project that flags likely-fraudulent credit card transactions
in real time, built for the **Crixsoft Solution — Artificial Intelligence Internship**.

> 📌 Internship domain: Artificial Intelligence · Project 3 (AI for Fraud Detection)

## Overview

Fraud detection is a classic imbalanced classification problem: fraudulent
transactions are rare (often <2% of all transactions), but missing one is
costly and flagging too many legitimate transactions annoys customers. This
project builds a full pipeline — from data to a deployable model — that
tackles that imbalance properly instead of chasing raw accuracy.

**What it does:**
- Simulates a realistic, imbalanced transaction dataset (behavioral +
  transactional features)
- Trains and compares Logistic Regression and Random Forest classifiers
- Rebalances the *training* data with SMOTE (never touching test data, to
  keep evaluation honest)
- Evaluates with Precision / Recall / F1 / ROC-AUC — the metrics that
  actually matter for imbalanced fraud data
- Ships a CLI predictor and a Streamlit demo app for live testing

## Results

Trained on 50,000 simulated transactions (1.2% fraud rate):

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.83 | 0.98 | 0.90 | 0.9996 |
| Random Forest | 0.88 | 0.93 | 0.90 | 0.9994 |

The pipeline auto-selects the higher ROC-AUC model (Logistic Regression here)
and saves it to `models/fraud_model.pkl`.

See `outputs/confusion_matrix.png` and `outputs/roc_curve.png` after running
evaluation.

## Project Structure

```
fraud-detection-ai/
├── data/
│   └── generate_data.py     # creates the synthetic transaction dataset
├── src/
│   ├── preprocess.py        # shared feature/scaling logic
│   ├── train_model.py       # trains + compares models, saves the best one
│   ├── evaluate.py          # generates confusion matrix / ROC curve plots
│   └── predict.py           # CLI: score a single transaction
├── app/
│   └── streamlit_app.py     # interactive demo UI
├── models/                  # saved model + scaler (generated)
├── outputs/                 # saved evaluation plots (generated)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/Crixsoft_Solution_Fraud_Detection_AI.git
cd Crixsoft_Solution_Fraud_Detection_AI
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Pipeline

```bash
# 1. Generate the dataset
python data/generate_data.py

# 2. Train and save the best model
PYTHONPATH=src python src/train_model.py

# 3. Generate evaluation plots
PYTHONPATH=src python src/evaluate.py

# 4. Score a single transaction from the command line
PYTHONPATH=src python src/predict.py \
  --distance_from_home 120 --distance_from_last_transaction 80 \
  --ratio_to_median_purchase_price 5.2 --amount 480 --transaction_hour 3 \
  --repeat_retailer 0 --used_chip 0 --used_pin_number 0 --online_order 1

# 5. Launch the interactive demo
streamlit run app/streamlit_app.py
```

## Dataset

Real fraud datasets (e.g. Kaggle's Credit Card Fraud Detection dataset) carry
redistribution restrictions, so `data/generate_data.py` synthesizes a dataset
with the same structural properties: heavy class imbalance and features that
genuinely correlate with fraud (distance from home, purchase-amount ratio,
chip/PIN usage, online vs. in-person, time of day). Swap in a real dataset by
matching the column names in `src/preprocess.py`.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (Logistic Regression, Random Forest, metrics)
- imbalanced-learn (SMOTE)
- Streamlit (demo UI)
- Matplotlib / Seaborn (plots)

## Internship Submission Checklist

- [ ] Push this repo to GitHub as `Crixsoft Solution_Fraud_Detection_AI` (per instructions: `Crixsoft Solution_Project_Name`)
- [ ] Post an intern-status update on LinkedIn tagging **@Crixsoft Solution**
- [ ] Record a short video walking through the project (the Streamlit demo works well for this) and post it on LinkedIn with the GitHub repo link
- [ ] Submit the repo link via the official Submission Form

---
Built for the Crixsoft Solution AI Internship · [crixsoftsolution.com](https://www.crixsoftsolution.com)
