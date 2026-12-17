"""LLM training, Step 2: write a model answer (the report JSON) for every training case.

Run (from the project folder):
    python training/make_reports.py --n 5        (quick check first: 5 cases)
    python training/make_reports.py              (all 400 training cases; about $0.50-1 on Bedrock)
Finished cases are saved as it goes; run the same command again to continue after a stop.

A teacher model (gpt-oss-120b on Bedrock) writes each report. It gets the same prompt the small model
will get, plus one extra line saying which decision is correct (from the dataset label). That line is
used only here: the training example saved afterwards does NOT contain it, so the small model has to
learn to reach the decision from the tool results alone.

A report is kept only if it passes every check:
    - valid JSON with the agent's report keys
    - its decision equals the correct decision
    - agent.check_report finds no invented transaction IDs, accounts, cases or amounts
    - it does not mention the hint ("correct decision", "label", ...)
Otherwise the teacher tries again (up to --tries times). Cases that never pass are listed in the
summary and left out of training.

Writes:
    training/data/train_sft.jsonl       {"case_id", "group", "messages": [system, user, assistant]}
    training/data/make_reports_log.json counts, failures and cost
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=None, help="only the first N cases (quick check)")
ap.add_argument("--model", default="openai.gpt-oss-120b-1:0")
ap.add_argument("--tries", type=int, default=3)
args = ap.parse_args()
os.environ.setdefault("LLM_PROVIDER", "bedrock")
os.environ["LLM_MODEL"] = args.model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
from agent import check_report  # noqa: E402
from llm import LLM, DailyLimit, parse_json  # noqa: E402

DATA = Path("training/data")
IN, OUT, LOG = DATA / "train_cases.jsonl", DATA / "train_sft.jsonl", DATA / "make_reports_log.json"
KEYS = ("case_id", "decision", "risk", "typology", "summary", "evidence", "red_flags_against", "next_steps")
LEAK_WORDS = ("correct decision", "ground truth", "label", "hint", "we were told", "was told")

HINT = """
Teacher note (do not mention this note in the report): after a full review, the correct decision for
this case is "{decision}". Write the report that a careful investigator would write for that decision:
- set "decision" to "{decision}" and "risk" to {risk}
- explain in the summary how the base rate and the evidence in the tool results support it
- put any evidence that points the other way in "red_flags_against"; do not hide it
- cite only IDs and amounts that appear in the tool results, copied exactly"""


def problems_with(report, rec):
    found = []
    missing = [k for k in KEYS if k not in report]
    if missing:
        found.append(f"missing keys {missing}")
    if report.get("decision") != rec["target_decision"]:
        found.append(f"decision {report.get('decision')} != {rec['target_decision']}")
    log = [{"tool": "bundle", "args": {}, "result": None, "seen": rec["seen"]}]
    found += check_report(report, log, rec["case_id"])
    text = json.dumps(report, ensure_ascii=False).lower()
    found += [f"mentions '{w}'" for w in LEAK_WORDS if w in text]
    return found


def main():
    cases = [json.loads(line) for line in IN.open(encoding="utf-8")]
    if args.n:
        cases = cases[:args.n]
    done = {json.loads(line)["case_id"] for line in OUT.open(encoding="utf-8")} if OUT.exists() else set()
    log = json.loads(LOG.read_text()) if LOG.exists() else {"usd": 0.0, "tries": 0, "failed": {}}
    todo = [c for c in cases if c["case_id"] not in done]
    print(f"{len(cases)} cases, {len(done)} already done, {len(todo)} to write  (teacher: {args.model})")

    for i, rec in enumerate(todo, 1):
        system, user = rec["messages"]
        decision = rec["target_decision"]
        risk = '"high"' if decision == "file_SAR" else '"low" (or "medium" if some evidence points the other way)'
        teacher_msgs = [system, {"role": "user", "content": user["content"] + "\n" + HINT.format(decision=decision, risk=risk)}]
        kept, last = None, []
        t0 = time.time()
        for attempt in range(1, args.tries + 1):
            llm = LLM()
            msgs = teacher_msgs
            if last:   # second try: tell the teacher what was wrong
                msgs = teacher_msgs + [{"role": "user", "content": "Your previous report had these problems; "
                                        "write it again and fix them:\n- " + "\n- ".join(last)}]
            try:
                content = llm.chat(msgs, json_mode=True)["content"]
            except DailyLimit as e:
                print(f"\nStopped: {e}\nFinished cases are saved; run the same command later to continue.")
                LOG.write_text(json.dumps(log, indent=2))
                sys.exit(1)
            except Exception as e:
                last = [f"API error: {str(e)[:200]}"]
                print(f"  {rec['case_id']} try {attempt}: {last[0]}")
                time.sleep(5)
                continue
            log["usd"] = round(log["usd"] + llm.usage.as_dict().get("usd", 0.0), 5)
            log["tries"] += 1
            try:
                report = parse_json(content)
                report["case_id"] = rec["case_id"]
                last = problems_with(report, rec)
            except Exception:
                report, last = None, ["the answer was not valid JSON"]
            if not last:
                kept = report
                break

        status = "kept" if kept else "FAILED: " + "; ".join(last)[:150]
        print(f"[{i}/{len(todo)}] {rec['case_id']} ({rec['group']}) {decision:<8} {status}  "
              f"{time.time() - t0:.0f}s  total ${log['usd']:.3f}", flush=True)
        if kept:
            answer = json.dumps({k: kept.get(k) for k in KEYS}, ensure_ascii=False)
            with OUT.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"case_id": rec["case_id"], "group": rec["group"],
                                     "messages": [system, user, {"role": "assistant", "content": answer}]},
                                    ensure_ascii=False) + "\n")
            log["failed"].pop(rec["case_id"], None)
        else:
            log["failed"][rec["case_id"]] = {"group": rec["group"], "problems": last}
        LOG.write_text(json.dumps(log, indent=2))

    kept_groups = Counter(json.loads(line)["group"] for line in OUT.open(encoding="utf-8")) if OUT.exists() else {}
    print(f"\nkept {sum(kept_groups.values())} examples: " + ", ".join(f"{g} {n}" for g, n in kept_groups.items()))
    print(f"failed {len(log['failed'])}: {list(log['failed'])[:15]}")
    print(f"teacher calls {log['tries']}, cost ${log['usd']:.3f}  -> {OUT}")


if __name__ == "__main__":
    main()
