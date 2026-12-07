"""Phase 3, Step 2: turn 5 million bank transfers into a graph and compute network features.

Run (from the project folder):   python graph/build_aml_features.py
Reads data/aml/HI-Small_Trans.csv (or .csv.gz) and data/aml/HI-Small_Patterns.txt.
Writes data/aml/features.parquet.

Data: IBM AMLworld HI-Small (synthetic, CDLA-Sharing 1.0): 515,088 accounts, 5,078,345
transactions, 0.10% laundering, with 8 laundering shapes (fan-in, fan-out, cycle, ...).

Each transaction is an edge  sender -> receiver  at a time. For every edge we compute
features from the graph AS IT WAS JUST BEFORE that minute (only earlier transactions),
so the model could run live without seeing the future, the same rule as Phase 1.
No feature uses any laundering label.
"""
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

AML = Path("data/aml")
LAST_DAY = "2022-09-10"   # see the note in load()
WINDOW_MIN = 24 * 60      # "recent" = the last 24 hours


def load():
    path = AML / "HI-Small_Trans.csv"
    if not path.exists():
        path = AML / "HI-Small_Trans.csv.gz"
    d = pd.read_csv(path, dtype={"From Bank": str, "Account": str, "To Bank": str, "Account.1": str})
    d["ts"] = pd.to_datetime(d["Timestamp"], format="%Y/%m/%d %H:%M")
    # After 10 Sep the simulation stops creating normal transactions but laundering goes
    # on (on 11-18 Sep, 1,108 transactions of which 655 are laundering). Keeping those days
    # would let a model learn "late date = laundering", the same kind of leakage as in
    # Phase 1, so they are dropped.
    n0 = len(d)
    d = d[d["ts"] < pd.Timestamp(LAST_DAY) + pd.Timedelta(days=1)].copy()
    print(f"kept {len(d):,} of {n0:,} transactions (1-{LAST_DAY[-2:]} Sep)")
    d["src"] = d["From Bank"] + "_" + d["Account"]
    d["dst"] = d["To Bank"] + "_" + d["Account.1"]
    d["minute"] = ((d["ts"] - pd.Timestamp("2022-09-01")).dt.total_seconds() // 60).astype(np.int64)
    return d.sort_values(["minute"], kind="stable").reset_index(drop=True)


def attach_patterns(d):
    """Mark each laundering transaction with its pattern (fan-in, cycle, ...) and attempt id."""
    rows, kind, attempt = [], None, -1
    for line in (AML / "HI-Small_Patterns.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            kind = line.split("-", 1)[1].split(":")[0].strip().lower()
            attempt += 1
        elif line.startswith("END"):
            kind = None
        elif kind and line.strip():
            p = line.split(",")
            rows.append((p[0], p[1] + "_" + p[2], p[3] + "_" + p[4], round(float(p[7]), 2), kind, attempt))
    pat = pd.DataFrame(rows, columns=["Timestamp", "src", "dst", "amt", "pattern", "attempt"])
    pat = pat.drop_duplicates(["Timestamp", "src", "dst", "amt"])
    d["amt"] = d["Amount Paid"].round(2)
    d = d.merge(pat, on=["Timestamp", "src", "dst", "amt"], how="left")
    d["pattern"] = d["pattern"].fillna(pd.Series(np.where(d["Is Laundering"] == 1, "not classified", ""), index=d.index))
    d["attempt"] = d["attempt"].fillna(-1).astype(int)
    lab = d[d["Is Laundering"] == 1]
    print(f"laundering transactions: {len(lab):,}; with a named pattern: {(lab['pattern'] != 'not classified').sum():,}")
    return d.drop(columns="amt")


def transaction_features(d):
    """What a rule engine sees in one transaction, without any graph."""
    f = pd.DataFrame(index=d.index)
    f["log_amount"] = np.log1p(d["Amount Paid"])
    f["hour"] = d["ts"].dt.hour
    f["weekday"] = d["ts"].dt.weekday
    f["self_transfer"] = (d["src"] == d["dst"]).astype(int)
    f["cross_bank"] = (d["From Bank"] != d["To Bank"]).astype(int)
    f["currency_change"] = (d["Payment Currency"] != d["Receiving Currency"]).astype(int)
    f["round_amount"] = (d["Amount Paid"] % 100 == 0).astype(int)
    for fmt in ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]:
        f[f"fmt_{fmt.lower().replace(' ', '_')}"] = (d["Payment Format"] == fmt).astype(int)
    for cur in ["US Dollar", "Euro", "Yuan", "Bitcoin", "Rupee", "Yen", "Ruble"]:
        f[f"cur_{cur.lower().replace(' ', '_')}"] = (d["Payment Currency"] == cur).astype(int)
    return f


GRAPH_COLS = [
    "src_out_deg", "src_out_distinct", "src_in_deg", "src_in_distinct",
    "dst_in_deg", "dst_in_distinct", "dst_out_deg", "dst_out_distinct",
    "src_in_24h", "src_out_24h", "dst_in_24h", "dst_out_24h",
    "src_forward_ratio_24h", "src_mins_since_in", "dst_mins_since_in",
    "pair_prior_txns", "reverse_edge", "cycle3",
    "src_out_distinct_24h", "dst_in_distinct_24h", "src_mins_since_out", "dst_mins_since_out",
    "src_ach_out_share", "src_ach_in_share", "dst_ach_in_share", "amount_vs_src_usual",
]


def graph_arrays(d):
    """The few columns the graph pass needs, as plain arrays (so the big table can be freed)."""
    # integer account ids use far less memory than the text ids in the dictionaries below
    codes, _ = pd.factorize(pd.concat([d["src"], d["dst"]], ignore_index=True))
    return {"src": codes[: len(d)], "dst": codes[len(d):], "n_acc": int(codes.max()) + 1,
            "minute": d["minute"].to_numpy(), "usd": d["Amount Paid"].to_numpy(np.float64),
            "ach": (d["Payment Format"] == "ACH").to_numpy()}


def graph_features(a):
    """Network features from the graph just before each minute (earlier transactions only)."""
    src, dst, n_acc = a["src"].tolist(), a["dst"].tolist(), a["n_acc"]
    minute = a["minute"].tolist()
    usd = a["usd"].tolist()  # amounts are in mixed currencies; used only as ratios per account
    log_amt = np.log1p(a["usd"]).tolist()
    ach = a["ach"].tolist()

    out_n, in_n = defaultdict(int), defaultdict(int)          # degrees
    out_set, in_set = defaultdict(set), defaultdict(set)      # distinct neighbours
    pair = defaultdict(int)
    last_in, last_out = {}, {}
    ach_out, ach_in = defaultdict(int), defaultdict(int)           # how often an account uses ACH
    sum_log_out = defaultdict(float)                               # for "is this amount unusual for the sender?"
    recent_in, recent_out = defaultdict(deque), defaultdict(deque)   # row numbers of the last 24h (row -> minute, amount, other account)

    def prune(q, now):
        while q and minute[q[0]] < now - WINDOW_MIN:
            q.popleft()

    n = len(src)
    out = np.zeros((n, len(GRAPH_COLS)), dtype=np.float32)
    i, t0, next_report = 0, time.time(), 500_000
    while i < n:
        j = i
        while j < n and minute[j] == minute[i]:
            j += 1
        now = minute[i]
        # 1. features for every transaction in this minute, from the state before it
        for k in range(i, j):
            s, r = src[k], dst[k]
            for q in (recent_in[s], recent_out[s], recent_in[r], recent_out[r]):
                prune(q, now)
            in_amt = sum(usd[x] for x in recent_in[s])
            cyc = 0
            if s != r and out_set[r] and in_set[s]:
                a, b = (out_set[r], in_set[s]) if len(out_set[r]) < len(in_set[s]) else (in_set[s], out_set[r])
                cyc = int(any(x in b for x in a))
            out[k] = (
                out_n[s], len(out_set[s]), in_n[s], len(in_set[s]),
                in_n[r], len(in_set[r]), out_n[r], len(out_set[r]),
                len(recent_in[s]), len(recent_out[s]), len(recent_in[r]), len(recent_out[r]),
                usd[k] / in_amt if in_amt > 0 else -1,
                now - last_in[s] if s in last_in else -1,
                now - last_in[r] if r in last_in else -1,
                pair.get(s * n_acc + r, 0), int(pair.get(r * n_acc + s, 0) > 0), cyc,
                len({dst[x] for x in recent_out[s]}), len({src[x] for x in recent_in[r]}),
                now - last_out[s] if s in last_out else -1,
                now - last_out[r] if r in last_out else -1,
                ach_out[s] / out_n[s] if out_n[s] else -1,
                ach_in[s] / in_n[s] if in_n[s] else -1,
                ach_in[r] / in_n[r] if in_n[r] else -1,
                log_amt[k] - sum_log_out[s] / out_n[s] if out_n[s] else 0,
            )
        # 2. then add this minute's transactions to the graph
        for k in range(i, j):
            s, r = src[k], dst[k]
            out_n[s] += 1; in_n[r] += 1
            out_set[s].add(r); in_set[r].add(s)
            pair[s * n_acc + r] += 1
            last_in[r] = now; last_out[s] = now
            if ach[k]:
                ach_out[s] += 1; ach_in[r] += 1
            sum_log_out[s] += log_amt[k]
            recent_in[r].append(k); recent_out[s].append(k)
        i = j
        if i >= next_report:
            print(f"  {i:,}/{n:,} transactions ({time.time() - t0:.0f}s)", flush=True)
            next_report += 500_000
    del out_n, in_n, out_set, in_set, pair, last_in, last_out, ach_out, ach_in, sum_log_out, recent_in, recent_out
    for c in ["src_out_deg", "src_in_deg", "dst_in_deg", "dst_out_deg", "pair_prior_txns"]:
        k = GRAPH_COLS.index(c)
        np.log1p(out[:, k], out=out[:, k])
    return out


if __name__ == "__main__":
    import gc
    t = time.time()
    d = attach_patterns(load())
    print("computing transaction features...")
    tf = transaction_features(d)
    keep = d[["minute", "src", "dst", "Amount Paid", "Payment Currency", "Payment Format",
              "Is Laundering", "pattern", "attempt"]].rename(columns={"Is Laundering": "label", "Amount Paid": "amount"})
    part = AML / "_part_txn.parquet"          # park these on disk so the graph pass has the memory to itself
    pd.concat([keep.reset_index(drop=True), tf.reset_index(drop=True)], axis=1).to_parquet(part, index=False)
    arrays = graph_arrays(d)
    del d, tf, keep
    gc.collect()
    print("computing graph features (one pass over the transactions in time order)...")
    gf = graph_features(arrays)
    del arrays
    gc.collect()
    # join with pyarrow, not pandas: text columns stay compact and nothing is copied twice
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(part)
    for k, c in enumerate(GRAPH_COLS):
        table = table.append_column(c, pa.array(gf[:, k]))
    pq.write_table(table, AML / "features.parquet")
    part.unlink()
    print(f"saved {AML / 'features.parquet'}: {table.num_rows:,} rows, {table.num_columns - 9 - len(GRAPH_COLS)} transaction + "
          f"{len(GRAPH_COLS)} graph features ({time.time() - t:.0f}s)")
