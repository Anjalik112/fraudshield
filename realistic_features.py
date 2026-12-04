"""The leakage-free feature set (decided in leakage_check.py), shared by later steps.

Only uses what a bank knows BEFORE approving a payment: amount, type, time, the sender's
balance before, and the receiver's earlier payments.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "is_transfer", "log_amount", "hour_of_day", "sender_balance_before", "share_of_balance",
    "drains_balance", "sender_balance_zero", "amount_at_cap", "receiver_prior_txns",
    "receiver_prior_amount", "receiver_hours_since_last",
]

# Plain-English names, used when explaining a decision
LABELS = {
    "is_transfer": "transaction type is TRANSFER",
    "log_amount": "amount",
    "hour_of_day": "hour of day",
    "sender_balance_before": "sender's balance before",
    "share_of_balance": "share of the balance moved",
    "drains_balance": "moves the whole balance",
    "sender_balance_zero": "sender's balance was 0",
    "amount_at_cap": "amount at the 1-crore limit",
    "receiver_prior_txns": "receiver's earlier payments",
    "receiver_prior_amount": "money the receiver got before",
    "receiver_hours_since_last": "hours since receiver's last payment",
}


def load(data_dir: Path = Path("data")) -> pd.DataFrame:
    """train + test with the realistic features, in time order. Column _part = train/test."""
    train = pd.read_parquet(data_dir / "train.parquet").assign(_part="train")
    test = pd.read_parquet(data_dir / "test.parquet").assign(_part="test")
    df = pd.concat([train, test], ignore_index=True).sort_values("step", kind="stable").reset_index(drop=True)
    df["amount"] = np.expm1(df["log_amount"])
    df["drains_balance"] = (df["amount"] >= df["sender_balance_before"]).astype(int)
    df["sender_balance_zero"] = (df["sender_balance_before"] == 0).astype(int)
    df["receiver_prior_amount"] = df.groupby("nameDest")["amount"].cumsum() - df["amount"]
    last = df.groupby("nameDest")["step"].shift(1)
    df["receiver_hours_since_last"] = (df["step"] - last).fillna(-1)
    return df
