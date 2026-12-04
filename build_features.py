"""Step 2: turn raw transactions into features a model can learn from.

Run:  python build_features.py
Reads data/paysim.csv, writes data/train.parquet and data/test.parquet.

Rules followed here (each one is a common interview question):
1. Keep only TRANSFER and CASH_OUT: every fraud in the data is one of these two types.
2. Use only information available at the moment of the transaction (no peeking at the
   future), so the model would work the same way in a live bank system.
3. Split by TIME, not randomly: train on the first ~3 weeks, test on the last week.
   A random split lets the model see the future and makes the score look better than
   it would be in production.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
TEST_FROM_STEP = 550  # step = hour of the simulation (1..743). Hours 550+ ~ the last week.

print("Reading data...")
df = pd.read_csv(DATA / "paysim.csv")

# 1. Only the two transaction types where fraud happens
df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
df = df.sort_values("step", kind="stable").reset_index(drop=True)
print(f"TRANSFER + CASH_OUT: {len(df):,} rows, {df['isFraud'].sum():,} frauds")

# 2. Features
f = pd.DataFrame(index=df.index)
f["is_transfer"] = (df["type"] == "TRANSFER").astype(int)
f["amount"] = df["amount"]
f["log_amount"] = np.log1p(df["amount"])
f["hour_of_day"] = df["step"] % 24

# How much of the sender's money is moved? Fraudsters empty the account.
f["sender_balance_before"] = df["oldbalanceOrg"]
f["share_of_balance"] = df["amount"] / (df["oldbalanceOrg"] + 1)
f["empties_account"] = ((df["newbalanceOrig"] == 0) & (df["amount"] > 0)).astype(int)

# Do the balances add up? A mismatch means the books don't match the transaction.
f["sender_balance_error"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
f["receiver_balance_error"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
f["receiver_zero_before_and_after"] = ((df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0)).astype(int)

# The simulator caps a single transaction at 10,000,000, so big frauds hit the cap exactly
f["amount_at_cap"] = (df["amount"] >= 10_000_000).astype(int)

# Receiver history: how many times has this receiver been paid BEFORE this transaction?
# (cumcount only counts earlier rows, so there's no peeking at the future)
f["receiver_prior_txns"] = df.groupby("nameDest").cumcount()

f["step"] = df["step"]
f["isFraud"] = df["isFraud"]
f["nameOrig"] = df["nameOrig"]
f["nameDest"] = df["nameDest"]

# 3. Time-based split
train = f[f["step"] < TEST_FROM_STEP]
test = f[f["step"] >= TEST_FROM_STEP]
train.to_parquet(DATA / "train.parquet", index=False)
test.to_parquet(DATA / "test.parquet", index=False)
print(f"train: {len(train):,} rows ({train['isFraud'].mean():.3%} fraud)  hours 1-{TEST_FROM_STEP - 1}")
print(f"test:  {len(test):,} rows ({test['isFraud'].mean():.3%} fraud)  hours {TEST_FROM_STEP}+")

# Which features separate fraud from normal? (computed on train only)
print("\n=== Average feature value: normal vs fraud (train) ===")
cols = [c for c in f.columns if c not in ("step", "isFraud", "nameOrig", "nameDest")]
summary = train.groupby("isFraud")[cols].mean().T
summary.columns = ["normal", "fraud"]
print(summary.round(3).to_string())
