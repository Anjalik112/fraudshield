"""Step 1: first look at the PaySim transaction data.

Run:  python explore_data.py
It reads data/paysim.csv and prints what we need to know before building any model.
"""
from pathlib import Path

import pandas as pd

DATA = Path("data/paysim.csv")

df = pd.read_csv(DATA)

print("=== Size ===")
print(f"{len(df):,} transactions, {df.shape[1]} columns")
print(df.columns.tolist())

print("\n=== First 5 rows ===")
print(df.head().to_string())

print("\n=== How rare is fraud? ===")
fraud = df["isFraud"].sum()
print(f"fraud: {fraud:,} of {len(df):,} = {fraud / len(df):.4%}")
print("-> A model that always says 'not fraud' is", f"{1 - fraud / len(df):.2%}", "accurate.")
print("   That's why we will NOT use accuracy to judge our model.")

print("\n=== Fraud by transaction type ===")
by_type = df.groupby("type")["isFraud"].agg(transactions="count", frauds="sum")
by_type["fraud_rate"] = (by_type["frauds"] / by_type["transactions"]).map("{:.4%}".format)
print(by_type.to_string())

print("\n=== Amounts: normal vs fraud ===")
print(df.groupby("isFraud")["amount"].describe().round(0).to_string())

print("\n=== The bank's old rule (isFlaggedFraud) ===")
flagged = df["isFlaggedFraud"].sum()
caught = df.loc[df["isFlaggedFraud"] == 1, "isFraud"].sum()
print(f"rule flagged {flagged:,} transactions; it caught {caught:,} of {fraud:,} frauds ({caught / fraud:.2%})")
print("-> This is the baseline our model has to beat.")
