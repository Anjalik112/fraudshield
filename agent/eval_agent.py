"""Phase 4, Step 4: does the agent make good decisions, and does it make things up?

Run (from the project folder):   python agent/eval_agent.py            (12 cases, ~15-25 min on Groq's free tier)
                                 python agent/eval_agent.py --n 4      (quick check)
Finished cases are saved as it goes; run it again to continue after a stop or Groq's daily limit.
Writes reports/agent_eval_v2.json, reports/agent_eval_v2_cases.csv and the full reports in
reports/agent_eval_v2_reports.jsonl. (Version 1, without alert_statistics, is kept as agent_eval_cases.csv.)

Three investigators get the same cases:
  rule      no LLM: file_SAR when the past hit rate of similar alerts (alert_statistics) is 50%+, else close
  baseline  one LLM call with a fixed bundle of tool outputs pasted in (case, typology,
            the 4 busiest accounts, one model explanation); no tool choice, no verifier
  agent     the LangGraph investigator: chooses its own tool calls, then the verifier checks
            its report and sends it back once if it cites anything it never saw
The truth comes from the dataset's labels (ground_truth table), which only this script reads.
A case counts as laundering when most of its flagged transfers are laundering.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from agent import REPORT_PROMPT, SYSTEM, check_report, citations, investigate_case, view  # noqa: E402
from llm import LLM, DailyLimit, parse_json  # noqa: E402
from tools import Investigator  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12)
args = ap.parse_args()

inv = Investigator()
truth = inv.con.execute("""select case_id, count(*) n, avg(label) as share from cases join ground_truth using (txn_id)
                           group by 1""").df()
truth["laundering"] = truth["share"] >= 0.5
rng = random.Random(7)
groups = {
    "ring, laundering": truth[(truth.n > 1) & truth.laundering].case_id.tolist(),
    "ring, not laundering": truth[(truth.n > 1) & ~truth.laundering].case_id.tolist(),
    "lone alert, laundering": truth[(truth.n == 1) & truth.laundering].case_id.tolist(),
    "lone alert, not laundering": truth[(truth.n == 1) & ~truth.laundering].case_id.tolist(),
}
# a balanced set: half laundering, half not, rings and lone alerts
share = {"ring, laundering": 0.25, "ring, not laundering": 0.25, "lone alert, laundering": 0.25, "lone alert, not laundering": 0.25}
sample = []
for g, ids in groups.items():
    k = min(len(ids), round(args.n * share[g]))
    sample += [(c, g) for c in rng.sample(sorted(ids), k)]
print(f"{len(sample)} cases: " + ", ".join(f"{g} {sum(1 for _, x in sample if x == g)}" for g in groups))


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
    t = time.time()
    try:
        report = parse_json(llm.chat(msgs, json_mode=True)["content"])
    except Exception:
        report = {"decision": "monitor", "parse_error": True}
    problems = check_report(report, log, case_id)
    return {"report": report, "first_draft_problems": problems, "problems_left": problems, "n_tools": len(log),
            "usage": llm.usage.as_dict(), "seconds": time.time() - t}


def rule(case_id):
    s = inv.alert_statistics(case_id)
    d = "file_SAR" if s["hit_rate"] >= 0.5 else "close"
    return {"report": {"decision": d, "risk": "high" if d == "file_SAR" else "low"}, "first_draft_problems": [],
            "problems_left": [], "n_tools": 1, "usage": {"usd": 0.0}}


# results of different models go to different files, so they never mix
TAG = "" if LLM().model == "openai/gpt-oss-120b" else "_" + LLM().model.split("/")[-1]
OUT = Path(f"reports/agent_eval_v2{TAG}_cases.csv")
REPORTS_OUT = Path(f"reports/agent_eval_v2{TAG}_reports.jsonl")
print(f"model: {LLM().model} -> {OUT}")
Path("reports").mkdir(exist_ok=True)
rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
done = {(r["case_id"], r["method"]) for r in rows}
for i, (cid, group) in enumerate(sample, 1):
    is_l = bool(truth.set_index("case_id").loc[cid, "laundering"])
    for name in ("rule", "baseline", "agent"):
        if (cid, name) in done:
            continue
        t = time.time()
        try:
            if name == "agent":
                r = investigate_case(cid, inv=inv)
                r["n_tools"] = len(r["tool_calls"])
            elif name == "baseline":
                r = baseline(cid)
            else:
                r = rule(cid)
        except DailyLimit as e:
            print(f"\nStopped: {e}\nFinished cases are saved; run the same command later to continue.")
            sys.exit(1)
        except Exception as e:
            print(f"  {cid} {name} failed: {e}")
            continue
        rep = r["report"] or {}
        d = rep.get("decision")
        rows.append({"case_id": cid, "group": group, "laundering": is_l, "method": name, "decision": d,
                     "risk": rep.get("risk"), "typology": rep.get("typology"),
                     "correct": (d == "file_SAR") if is_l else (d in ("monitor", "close")),
                     "missed_laundering_closed": is_l and d == "close",
                     "citations": citations(rep), "draft_problems": len(r["first_draft_problems"]),
                     "final_problems": len(r["problems_left"]), "tools": r["n_tools"],
                     "seconds": round(time.time() - t, 1), **{"usd": 0.0, "tokens_in": 0, "tokens_out": 0, **r["usage"]}})
        print(f"[{i}/{len(sample)}] {cid} ({group}) {name:<8} -> {str(d):<9} {'ok ' if rows[-1]['correct'] else 'WRONG'} "
              f"problems {rows[-1]['draft_problems']}->{rows[-1]['final_problems']}  tools {r['n_tools']}  "
              f"{rows[-1]['seconds']}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)   # save as we go
        with REPORTS_OUT.open("a", encoding="utf-8") as fh:   # full reports, for error analysis
            fh.write(json.dumps({"case_id": cid, "method": name, "laundering": is_l, "report": rep,
                                 "tools": r.get("tool_calls"), "problems": r.get("first_draft_problems")},
                                default=str) + "\n")

df = pd.DataFrame(rows)
summary = {}
for name, g in df.groupby("method"):
    sar = g[g.decision == "file_SAR"]
    summary[name] = {
        "cases": len(g), "decision_accuracy": round(g.correct.mean(), 3),
        "SAR_precision": round(sar.laundering.mean(), 3) if len(sar) else None,
        "SAR_recall": round((g.laundering & (g.decision == "file_SAR")).sum() / max(g.laundering.sum(), 1), 3),
        "laundering_closed_by_mistake": int(g.missed_laundering_closed.sum()),
        "reports_with_invented_citations_first_draft": int((g.draft_problems > 0).sum()),
        "reports_with_invented_citations_final": int((g.final_problems > 0).sum()),
        "avg_citations": round(g.citations.mean(), 1), "avg_tool_calls": round(g.tools.mean(), 1),
        "avg_seconds": round(g.seconds.mean(), 1), "avg_usd_per_case": round(g.usd.mean(), 5),
        "accuracy_by_group": g.groupby("group").correct.mean().round(2).to_dict(),
    }
Path(f"reports/agent_eval_v2{TAG}.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
