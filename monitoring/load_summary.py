"""Turn Locust's *_stats.csv into a small markdown table: python monitoring/load_summary.py reports/load_hf_stats.csv"""
import sys

import pandas as pd

d = pd.read_csv(sys.argv[1])
d = d[["Name", "Request Count", "Failure Count", "50%", "95%", "99%", "Requests/s"]]
d.columns = ["endpoint", "requests", "failures", "p50 ms", "p95 ms", "p99 ms", "req/s"]
print(d.to_markdown(index=False, floatfmt=".1f"))
