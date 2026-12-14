"""Compare every model run of eval_v3 in one table: python agent/compare_models.py

Reads reports/eval_v3/*_cases.csv and writes reports/eval_v3/comparison.md and comparison.json.
- accuracy with a 95% Wilson interval
- accuracy on each case group (innocent rings are the group the rule always gets wrong)
- an exact McNemar test of agent vs rule on the same cases: is the difference more than luck?
The rule needs no LLM, so its rows are the same in every file; it is reported once.
"""
import json
import math
from pathlib import Path

import pandas as pd

D = Path("reports/eval_v3")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a_correct, b_correct):
    """Two-sided exact McNemar p-value on paired 0/1 results. b = a right & b wrong, c = a wrong & b right."""
    b = int((a_correct & ~b_correct).sum())
    c = int((~a_correct & b_correct).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return b, c, min(1.0, p)


def pct(x):
    return f"{100 * x:.0f}%"


def main():
    files = sorted(D.glob("*_cases.csv"))
    if not files:
        raise SystemExit("no results yet: run agent/eval_v3.py first")
    runs = {f.name.removesuffix("_cases.csv"): pd.read_csv(f) for f in files}
    groups = ["ring, laundering", "ring, not laundering", "lone alert, laundering", "lone alert, not laundering"]
    rows, tests = [], []
    rule_done = False
    for name, df in runs.items():
        df["correct"] = df["correct"].astype(bool)
        for m in ("rule", "baseline", "agent"):
            g = df[df.method == m]
            if g.empty or (m == "rule" and rule_done):
                continue
            k, n = int(g.correct.sum()), len(g)
            lo, hi = wilson(k, n)
            sar = g[g.decision == "file_SAR"]
            row = {"run": "no LLM" if m == "rule" else name, "method": m, "n": n,
                   "accuracy": k / n, "ci_low": lo, "ci_high": hi,
                   "SAR_precision": sar.laundering.mean() if len(sar) else float("nan"),
                   "SAR_recall": (g.laundering & (g.decision == "file_SAR")).sum() / max(g.laundering.sum(), 1),
                   "invented_citations_final": int((g.final_problems > 0).sum()),
                   "usd_per_case": g.usd.mean(), "seconds_per_case": g.seconds.mean()}
            for grp in groups:
                x = g[g.group == grp]
                row[grp] = f"{int(x.correct.sum())}/{len(x)}"
            rows.append(row)
            rule_done |= m == "rule"
        # paired tests on the cases both methods finished
        piv = df.pivot_table(index="case_id", columns="method", values="correct", aggfunc="first").dropna()
        for a, b in (("agent", "rule"), ("agent", "baseline")):
            if a in piv and b in piv:
                only_a, only_b, p = mcnemar_exact(piv[a].astype(bool), piv[b].astype(bool))
                tests.append({"run": name, "compare": f"{a} vs {b}", "paired_cases": len(piv),
                              f"{a}_right_{b}_wrong": only_a, f"{b}_right_{a}_wrong": only_b, "p_value": round(p, 4)})

    t = pd.DataFrame(rows)
    lines = ["# Investigator agent: model comparison (eval v3)", "",
             "| Run | Method | Cases | Accuracy (95% CI) | SAR precision | SAR recall | "
             + " | ".join(groups) + " | Invented citations | $/case | s/case |",
             "|" + "---|" * 13]
    for _, r in t.iterrows():
        lines.append(f"| {r.run} | {r.method} | {r.n} | {pct(r.accuracy)} ({pct(r.ci_low)}–{pct(r.ci_high)}) | "
                     f"{'' if pd.isna(r.SAR_precision) else pct(r.SAR_precision)} | {pct(r.SAR_recall)} | "
                     + " | ".join(r[g] for g in groups)
                     + f" | {r.invented_citations_final} | {r.usd_per_case:.4f} | {r.seconds_per_case:.0f} |")
    lines += ["", "## Paired tests (exact McNemar)", "",
              ("A small p-value (< 0.05) means the difference between the two methods on the same cases "
               "is unlikely to be luck. With 72 cases, differences of a few cases are not significant."), ""]
    for x in tests:
        keys = [k for k in x if k.endswith("_wrong")]
        lines.append(f"- {x['run']}: {x['compare']} on {x['paired_cases']} cases: "
                     f"{keys[0]} = {x[keys[0]]}, {keys[1]} = {x[keys[1]]}, p = {x['p_value']}")
    (D / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (D / "comparison.json").write_text(json.dumps({"table": t.to_dict("records"), "tests": tests},
                                                  indent=2, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
