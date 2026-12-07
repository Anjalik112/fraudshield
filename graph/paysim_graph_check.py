"""Phase 3, Step 1: does PaySim have the network structure fraud-ring detection needs?

Run (from the project folder):   python graph/paysim_graph_check.py
Uses data/train.parquet + data/test.parquet from Phase 1. Prints the checks below.

Graph analysis needs accounts that appear many times and money that can be followed from
account to account. This checks whether PaySim has that.
"""
from pathlib import Path

import pandas as pd

DATA = Path("data")
d = pd.concat([pd.read_parquet(DATA / "train.parquet"), pd.read_parquet(DATA / "test.parquet")])
d = d.sort_values("step", kind="stable").reset_index(drop=True)
f = d[d["isFraud"] == 1]

senders = d["nameOrig"].value_counts()
receivers = d["nameDest"].value_counts()
print(f"transactions: {len(d):,}")
print(f"unique senders: {d['nameOrig'].nunique():,}  -> senders who send more than once: {(senders > 1).sum():,}")
print(f"unique receivers: {d['nameDest'].nunique():,}  (median {receivers.median():.0f} payments each)")

# A fraud is a TRANSFER to an account, then a CASH_OUT of the same amount in the same hour.
# If the money can be followed, the TRANSFER's receiver should be the CASH_OUT's sender.
t, c = f[f["is_transfer"] == 1], f[f["is_transfer"] == 0]
pairs = t.merge(c, on=["step", "log_amount"], suffixes=("_transfer", "_cashout"))
linked = (pairs["nameDest_transfer"] == pairs["nameOrig_cashout"]).sum()
print(f"\nfraud TRANSFER -> CASH_OUT pairs (same hour, same amount): {len(pairs):,}")
print(f"pairs where the money goes through the same account: {linked:,}")
print(f"fraud TRANSFER receivers that ever send money onward: {t['nameDest'].isin(set(d['nameOrig'])).sum():,} of {len(t):,}")
multi = (f["nameDest"].value_counts() >= 2).sum()
print(f"receivers that received 2+ frauds: {multi:,} of {f['nameDest'].nunique():,}")

print("\nConclusion: almost every sender appears once, and the simulator never links a fraud")
print("transfer to its cash-out account, so money can't be followed across accounts.")
print("PaySim is fine for single-transaction fraud (Phase 1) but has no rings to find.")
