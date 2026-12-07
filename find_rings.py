"""Phase 3, Step 4: from flagged transfers to laundering rings.

Run (from the project folder):   python graph/find_rings.py
Reads reports/aml_predictions_test.parquet (from train_aml_model.py), writes
reports/aml_rings.json and reports/aml_rings_top.txt.

An analyst doesn't want 1,000 separate alerts; they want "these 12 accounts are moving
money together". So the transfers the model flagged on the test days are joined into a
graph, and each connected group of accounts becomes one case. We then check, using the
dataset's pattern file, how many real laundering attempts these cases recover.
"""
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

REPORTS = Path("reports")
p = pd.read_parquet(REPORTS / "aml_predictions_test.parquet")
p["pattern"] = p["pattern"].fillna("")
flagged = p[p["flag"]]
print(f"test days: {len(p):,} transfers, {int(p['label'].sum()):,} laundering; model flagged {len(flagged):,}")

# 1. join flagged transfers into groups of connected accounts
g = nx.MultiDiGraph()
for r in flagged.itertuples():
    g.add_edge(r.src, r.dst, label=r.label, pattern=r.pattern, attempt=r.attempt, amount=r.amount,
               minute=r.minute)
cases = []
for nodes in nx.weakly_connected_components(g):
    sub = g.subgraph(nodes)
    edges = [d for _, _, d in sub.edges(data=True)]
    if len(edges) < 2:
        continue
    lab = [e["label"] for e in edges]
    pats = Counter(e["pattern"] for e in edges if e["label"] == 1 and e["pattern"])
    cases.append({
        "accounts": len(nodes), "transfers": len(edges), "laundering_transfers": int(sum(lab)),
        "purity": round(sum(lab) / len(edges), 3),
        "main_pattern": pats.most_common(1)[0][0] if pats else "",
        "attempts": sorted({int(e["attempt"]) for e in edges if e["attempt"] >= 0}),
        "hours_spanned": round((max(e["minute"] for e in edges) - min(e["minute"] for e in edges)) / 60, 1),
        "sample_accounts": sorted(nodes)[:6],
    })
cases.sort(key=lambda c: (-c["laundering_transfers"], -c["transfers"]))
singles = len(flagged) - sum(c["transfers"] for c in cases)
print(f"flagged transfers grouped into {len(cases):,} cases of 2+ transfers (+{singles:,} single alerts)")
pure = [c for c in cases if c["purity"] >= 0.5]
in_case = sum(c["transfers"] for c in cases)
prec_case = sum(c["laundering_transfers"] for c in cases) / max(in_case, 1)
prec_single = (int(flagged["label"].sum()) - sum(c["laundering_transfers"] for c in cases)) / max(singles, 1)
print(f"precision of flagged transfers inside a case: {prec_case:.0%}; of single alerts: {prec_single:.0%}")
print(f"cases that are mostly laundering (>=50% of transfers): {len(pure):,} of {len(cases):,}")

# 2. how many real laundering attempts do the cases recover?
att = p[p["attempt"] >= 0].groupby("attempt").agg(pattern=("pattern", "first"), total=("label", "size"),
                                                   flagged=("flag", "sum"))
att["recovered"] = att["flagged"] / att["total"] >= 0.5
print(f"\nlaundering attempts active on the test days: {len(att):,}")
print(f"attempts with at least half of their transfers flagged: {int(att['recovered'].sum()):,} ({att['recovered'].mean():.0%})")
by = att.groupby("pattern")["recovered"].agg(["sum", "count"])
print(f"  {'pattern':<16}{'recovered':>10}{'of':>5}")
for k, v in by.iterrows():
    print(f"  {k:<16}{int(v['sum']):>10}{int(v['count']):>5}")

# 3. the biggest cases, as an analyst would see them
lines = []
for i, c in enumerate(cases[:10], 1):
    lines.append(f"Case {i}: {c['accounts']} accounts, {c['transfers']} flagged transfers over {c['hours_spanned']} h; "
                 f"{c['laundering_transfers']} are laundering (purity {c['purity']:.0%}); "
                 f"main pattern: {c['main_pattern'] or 'none'}; accounts e.g. {', '.join(c['sample_accounts'][:3])}")
print("\nTop 10 cases:\n" + "\n".join(lines))
(REPORTS / "aml_rings_top.txt").write_text("\n".join(lines), encoding="utf-8")
(REPORTS / "aml_rings.json").write_text(json.dumps({
    "flagged_transfers": int(len(flagged)), "cases_2plus": len(cases), "single_alerts": int(singles),
    "cases_mostly_laundering": len(pure),
    "precision_in_cases": round(prec_case, 3), "precision_single_alerts": round(prec_single, 3),
    "attempts_active": int(len(att)), "attempts_recovered": int(att["recovered"].sum()),
    "recovered_by_pattern": {k: [int(v["sum"]), int(v["count"])] for k, v in by.iterrows()},
    "top_cases": cases[:20],
}, indent=2))
print("\nSaved reports/aml_rings.json and reports/aml_rings_top.txt")
