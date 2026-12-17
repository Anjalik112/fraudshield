"""LLM regression gate: fail CI if the served model's reports get worse.

CI has no GPU, so it does not run the model. It scores the saved answers of the deployed setup (vLLM, fp8) on the 72
held-out cases, frozen in tests/fixtures/llm_eval/. When a new model, prompt or serving setup is tried, its answers
replace candidate.jsonl (python training/regression_gate.py --freeze <preds file>) and this gate decides whether it
may ship. tests/test_llm_regression.py runs it on every push.

Checks, with limits set from the current deployed run (43/72 correct, 1 invalid JSON, 97% same decisions):
- correct decisions must not drop by more than 2 cases;
- invalid JSON must stay at 2 or fewer;
- after the check, the rewrite and the replacement step, no report may cite an ID or amount that is not in the data;
- decisions must match the trained model (transformers + adapter) on at least 90% of cases. This catches a model that
  looks fine but is not the one that was trained: the first vLLM merge wrote in the right style but matched only 46%.

Run: python training/regression_gate.py            (exit code 1 if any limit is broken)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "training")]
from agent import check_report, redact_unverified  # noqa: E402
from score_preds import correct, parse  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "llm_eval"
LIMITS = {"min_correct": 41, "max_invalid_json": 2, "max_unseen_after_replacement": 0, "min_same_as_reference": 0.90}


def load(path):
    return {r["case_id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def measure(cases, preds, reference):
    m = {"cases": len(cases), "correct": 0, "invalid_json": 0, "flagged_by_check": 0, "unseen_after_replacement": 0,
         "same_as_reference": 0}
    for cid, c in cases.items():
        rep = parse(preds[cid]["text"]) if cid in preds else {"parse_error": True}
        log = [{"seen": c["seen"]}]
        m["correct"] += correct(rep.get("decision"), c["laundering"])
        m["same_as_reference"] += rep.get("decision") == parse(reference[cid]["text"]).get("decision")
        if rep.get("parse_error"):
            m["invalid_json"] += 1
            continue
        m["flagged_by_check"] += any("does not" in p for p in check_report(rep, log, cid))
        shipped, _ = redact_unverified(rep, log, cid)
        m["unseen_after_replacement"] += any("does not" in p for p in check_report(shipped, log, cid))
    m["same_as_reference"] = round(m["same_as_reference"] / len(cases), 3)
    return m


def failures(m, limits=LIMITS):
    out = []
    if m["correct"] < limits["min_correct"]:
        out.append(f"correct decisions {m['correct']}/{m['cases']} < {limits['min_correct']}")
    if m["invalid_json"] > limits["max_invalid_json"]:
        out.append(f"invalid JSON {m['invalid_json']} > {limits['max_invalid_json']}")
    if m["unseen_after_replacement"] > limits["max_unseen_after_replacement"]:
        out.append(f"{m['unseen_after_replacement']} shipped reports cite something not in the data")
    if m["same_as_reference"] < limits["min_same_as_reference"]:
        out.append(f"same decision as the trained model on {m['same_as_reference']:.0%} of cases "
                   f"< {limits['min_same_as_reference']:.0%} (wrong model or broken merge?)")
    return out


def run(candidate=FIX / "candidate.jsonl"):
    return measure(load(FIX / "cases.jsonl"), load(candidate), load(FIX / "reference.jsonl"))


def freeze(candidate, reference=ROOT / "training" / "data" / "preds_ft_loop.jsonl",
           cases=ROOT / "training" / "data" / "eval_cases.jsonl"):
    """Write the slim fixtures CI reads: only the fields the gate needs."""
    FIX.mkdir(parents=True, exist_ok=True)
    keep = ("case_id", "group", "laundering", "seen")
    for src, dst, fields in ((cases, "cases.jsonl", keep), (candidate, "candidate.jsonl", ("case_id", "text")),
                             (reference, "reference.jsonl", ("case_id", "text"))):
        with open(FIX / dst, "w", encoding="utf-8", newline="\n") as f:
            for r in load(src).values():
                f.write(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n")
    print(f"froze {candidate} -> {FIX}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--freeze":
        freeze(Path(sys.argv[2]))
    m = run()
    print(json.dumps(m, indent=1))
    bad = failures(m)
    print("\n".join(f"FAIL: {b}" for b in bad) or "PASS: the served model meets every limit")
    sys.exit(1 if bad else 0)
