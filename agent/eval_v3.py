"""Agent evaluation v3: 72 cases, any model, with 95% confidence intervals.

v2 used only 8 cases on Groq's free tier, so one case moved accuracy by 12 points. v3 runs on Bedrock
(no daily cap) over 72 cases: all 9 innocent rings (the hard group: the rule gets 0/9) plus 21 from
each other group. The case list is fixed (seed 7), so every model sees exactly the same cases.

Run from the project folder, one model per command (each writes its own files, so they never mix):
  python agent/eval_v3.py --model openai.gpt-oss-20b-1:0
  python agent/eval_v3.py --model openai.gpt-oss-120b-1:0
  python agent/eval_v3.py --model <Claude model ID from the Bedrock console> --price 1.0,5.0
  python agent/eval_v3.py --n 4 --model ...        (quick check first)
  python agent/eval_v3.py --provider local --methods distilled   (the distilled 3B model served by vLLM, Phase 6)
Finished cases are saved as it goes; run the same command again to continue after a stop.
Then:  python agent/compare_models.py   -> reports/eval_v3/comparison.md

Methods (same as v2):
  rule      no LLM: file_SAR when the past hit rate of similar alerts is 50%+, else close
  baseline  one LLM call with a fixed bundle of tool outputs pasted in; no tool choice, no verifier
  agent     the LangGraph investigator with the citation verifier
  distilled the self-hosted 3B model: the baseline's one prompt, then check, one rewrite and replacement
            (agent.distilled_report)
Truth comes from the dataset labels (ground_truth), read only here. A case is laundering when most
of its flagged transfers are laundering.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=72)
ap.add_argument("--provider", default="bedrock")
ap.add_argument("--model", default=None, help="model ID; default openai.gpt-oss-120b-1:0 on Bedrock")
ap.add_argument("--price", default=None, help="'in,out' USD per 1M tokens, for models not in llm.PRICES")
ap.add_argument("--methods", default="rule,baseline,agent")
args = ap.parse_args()
os.environ["LLM_PROVIDER"] = args.provider
if args.model:
    os.environ["LLM_MODEL"] = args.model
if args.price:
    os.environ["LLM_PRICE"] = args.price

sys.path.insert(0, str(Path(__file__).parent))
from agent import (  # noqa: E402
    REPORT_PROMPT, SYSTEM, check_report, citations, distilled_report, investigate_case, view,
)
from llm import LLM, DailyLimit, parse_json  # noqa: E402
from tools import Investigator  # noqa: E402

GROUPS = ["ring, laundering", "ring, not laundering", "lone alert, laundering", "lone alert, not laundering"]


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n (better than +-2SE for small n or p near 0/1)."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


def pick_cases(truth, n, seed=7):
    """Fixed, stratified case list: every innocent ring (there are only 9), the rest split evenly."""
    rng = random.Random(seed)
    ids = {
        "ring, laundering": truth[(truth.n > 1) & truth.laundering].case_id,
        "ring, not laundering": truth[(truth.n > 1) & ~truth.laundering].case_id,
        "lone alert, laundering": truth[(truth.n == 1) & truth.laundering].case_id,
        "lone alert, not laundering": truth[(truth.n == 1) & ~truth.laundering].case_id,
    }
    ids = {g: sorted(v.tolist()) for g, v in ids.items()}
    k_inn = min(len(ids["ring, not laundering"]), max(1, n // 8))
    rest = n - k_inn
    k = {"ring, not laundering": k_inn}
    for i, g in enumerate([g for g in GROUPS if g != "ring, not laundering"]):
        k[g] = min(len(ids[g]), rest // 3 + (1 if i < rest % 3 else 0))
    return [(c, g) for g in GROUPS for c in rng.sample(ids[g], k[g])]


def main():
    inv = Investigator()
    truth = inv.con.execute("""select case_id, count(*) n, avg(label) as share
                               from cases join ground_truth using (txn_id) group by 1""").df()
    truth["laundering"] = truth["share"] >= 0.5
    is_laundering = truth.set_index("case_id").laundering.to_dict()
    sample = pick_cases(truth, args.n)
    name = LLM().name
    out_dir = Path("reports/eval_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT, REPORTS = out_dir / f"{name}_cases.csv", out_dir / f"{name}_reports.jsonl"
    print(f"{len(sample)} cases: " + ", ".join(f"{g} {sum(1 for _, x in sample if x == g)}" for g in GROUPS))
    print(f"model: {LLM().model} ({name}) -> {OUT}")

    def baseline(case_id):
        llm = LLM()
        case = inv.get_case(case_id)
        bundle = {"get_case": case, "alert_statistics": inv.alert_statistics(case_id),
                  "match_typology": inv.match_typology(case_id)}
        busiest = pd.Series([t["src"] for t in case["transfers"]] + [t["dst"] for t in case["transfers"]]).value_counts()
        for a in busiest.index[:3]:
            bundle[f"account_history {a}"] = inv.account_history(a)
        bundle["explain_transfer"] = inv.explain_transfer(case["transfers"][0]["txn_id"])
        log = [{"tool": k, "args": {}, "result": v, "seen": view(v, 1100)} for k, v in bundle.items()]
        pasted = "\n".join(f"{t['tool']}: {t['seen']}" for t in log)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Case {case_id}. Tool results:\n{pasted}\n\n{REPORT_PROMPT}"}]
        content = llm.chat(msgs, json_mode=True)["content"]   # API errors propagate: the case is skipped, never scored
        try:
            report = parse_json(content)
        except ValueError:   # the model answered but not in JSON: that is a real (wrong) answer, scored as monitor
            report = {"decision": "monitor", "parse_error": True}
        problems = check_report(report, log, case_id)
        return {"report": report, "first_draft_problems": problems, "problems_left": problems,
                "n_tools": len(log), "usage": llm.usage.as_dict(), "tool_calls": list(bundle)}

    def rule(case_id):
        s = inv.alert_statistics(case_id)
        d = "file_SAR" if s["hit_rate"] >= 0.5 else "close"
        return {"report": {"decision": d, "risk": "high" if d == "file_SAR" else "low"}, "first_draft_problems": [],
                "problems_left": [], "n_tools": 1, "usage": {"usd": 0.0}}

    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    done = {(r["case_id"], r["method"]) for r in rows}
    methods = args.methods.split(",")
    for i, (cid, group) in enumerate(sample, 1):
        is_l = bool(is_laundering[cid])
        for m in methods:
            if (cid, m) in done:
                continue
            t = time.time()
            try:
                if m == "agent":
                    r = investigate_case(cid, inv=inv)
                    r["n_tools"] = len(r["tool_calls"])
                elif m == "baseline":
                    r = baseline(cid)
                elif m == "distilled":
                    r = distilled_report(cid, inv=inv)
                else:
                    r = rule(cid)
            except DailyLimit as e:
                print(f"\nStopped: {e}\nFinished cases are saved; run the same command later to continue.")
                sys.exit(1)
            except Exception as e:
                print(f"  {cid} {m} failed: {str(e)[:300]}")
                continue
            if m != "rule" and not r["usage"].get("tokens_out"):
                print(f"  {cid} {m}: the LLM returned nothing, not scored")
                continue
            rep = r["report"] or {}
            d = rep.get("decision")
            rows.append({"case_id": cid, "group": group, "laundering": is_l, "method": m, "decision": d,
                         "risk": rep.get("risk"), "typology": rep.get("typology"),
                         "correct": (d == "file_SAR") if is_l else (d in ("monitor", "close")),
                         "missed_laundering_closed": is_l and d == "close",
                         "citations": citations(rep), "draft_problems": len(r["first_draft_problems"]),
                         "final_problems": len(r["problems_left"]), "tools": r["n_tools"],
                         "seconds": round(time.time() - t, 1),
                         "usd": 0.0, "tokens_in": 0, "tokens_out": 0, **r["usage"]})
            print(f"[{i}/{len(sample)}] {cid} ({group}) {m:<8} -> {d!s:<9} "
                  f"{'ok ' if rows[-1]['correct'] else 'WRONG'} problems {rows[-1]['draft_problems']}->"
                  f"{rows[-1]['final_problems']}  tools {r['n_tools']}  {rows[-1]['seconds']}s", flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
            with REPORTS.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"case_id": cid, "method": m, "laundering": is_l, "report": rep,
                                     "tools": r.get("tool_calls"), "problems": r.get("first_draft_problems")},
                                    default=str) + "\n")

    summary = summarize(pd.DataFrame(rows))
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def summarize(df):
    summary = {}
    for m, g in df.groupby("method"):
        sar = g[g.decision == "file_SAR"]
        k = int(g.correct.sum())
        summary[m] = {
            "cases": len(g), "decision_accuracy": round(k / len(g), 3), "accuracy_95ci": wilson(k, len(g)),
            "SAR_precision": round(sar.laundering.mean(), 3) if len(sar) else None,
            "SAR_recall": round((g.laundering & (g.decision == "file_SAR")).sum() / max(g.laundering.sum(), 1), 3),
            "laundering_closed_by_mistake": int(g.missed_laundering_closed.sum()),
            "reports_with_invented_citations_first_draft": int((g.draft_problems > 0).sum()),
            "reports_with_invented_citations_final": int((g.final_problems > 0).sum()),
            "avg_citations": round(g.citations.mean(), 1), "avg_tool_calls": round(g.tools.mean(), 1),
            "avg_seconds": round(g.seconds.mean(), 1), "avg_usd_per_case": round(g.usd.mean(), 5),
            "avg_tokens_in": round(g.tokens_in.mean()), "avg_tokens_out": round(g.tokens_out.mean()),
            "accuracy_by_group": {grp: {"correct": int(x.correct.sum()), "n": len(x),
                                        "ci": wilson(int(x.correct.sum()), len(x))}
                                  for grp, x in g.groupby("group")},
        }
    return summary


if __name__ == "__main__":
    main()
