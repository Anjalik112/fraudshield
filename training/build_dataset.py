"""LLM training, Step 1: turn every AML case into a training example for a small model.

Run (from the project folder):   python training/build_dataset.py

For each case it builds the same input the baseline method uses in agent/eval_v3.py (a fixed bundle of
tool results pasted into one prompt), and attaches the right decision from the dataset labels:
    laundering case  -> file_SAR        not laundering -> close

The 72 cases that eval_v3.py scores are kept OUT of training and written to a separate file, so the
fine-tuned model is always judged on cases it has never seen.

Writes:
    training/data/train_cases.jsonl   cases the model may learn from
    training/data/eval_cases.jsonl    the 72 held-out eval cases (used later by the CI eval)
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
from agent import REPORT_PROMPT, SYSTEM, view  # noqa: E402
from tools import Investigator  # noqa: E402

OUT = Path("training/data")
GROUPS = ["ring, laundering", "ring, not laundering", "lone alert, laundering", "lone alert, not laundering"]


def pick_cases(truth, n=72, seed=7):
    """Copy of pick_cases in agent/eval_v3.py (that file runs its command line on import).
    Same seed and logic, so this returns exactly the 72 cases eval_v3 scores."""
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


def group_of(row):
    return f"{'ring' if row.n > 1 else 'lone alert'}, {'laundering' if row.laundering else 'not laundering'}"


def bundle_prompt(inv, case_id):
    """Same tool bundle and prompt as baseline() in agent/eval_v3.py."""
    case = inv.get_case(case_id)
    bundle = {"get_case": case, "alert_statistics": inv.alert_statistics(case_id),
              "match_typology": inv.match_typology(case_id)}
    busiest = pd.Series([t["src"] for t in case["transfers"]] + [t["dst"] for t in case["transfers"]]).value_counts()
    for a in busiest.index[:3]:
        bundle[f"account_history {a}"] = inv.account_history(a)
    bundle["explain_transfer"] = inv.explain_transfer(case["transfers"][0]["txn_id"])
    log = [{"tool": k, "args": {}, "result": v, "seen": view(v, 1100)} for k, v in bundle.items()]
    pasted = "\n".join(f"{t['tool']}: {t['seen']}" for t in log)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Case {case_id}. Tool results:\n{pasted}\n\n{REPORT_PROMPT}"}]
    return messages, log


def main():
    inv = Investigator()
    truth = inv.con.execute("""select case_id, count(*) n, avg(label) as share
                               from cases join ground_truth using (txn_id) group by 1""").df()
    truth["laundering"] = truth["share"] >= 0.5
    eval_ids = {c for c, _ in pick_cases(truth)}
    assert len(eval_ids) == 72, f"expected 72 eval cases, got {len(eval_ids)}"

    OUT.mkdir(parents=True, exist_ok=True)
    files = {"train": open(OUT / "train_cases.jsonl", "w", encoding="utf-8"),
             "eval": open(OUT / "eval_cases.jsonl", "w", encoding="utf-8")}
    counts = {"train": Counter(), "eval": Counter()}
    for i, row in enumerate(truth.sort_values("case_id").itertuples(), 1):
        split = "eval" if row.case_id in eval_ids else "train"
        messages, log = bundle_prompt(inv, row.case_id)
        group = group_of(row)
        files[split].write(json.dumps({
            "case_id": row.case_id, "group": group, "laundering": bool(row.laundering),
            "target_decision": "file_SAR" if row.laundering else "close",
            "messages": messages,
            "seen": " ".join(t["seen"] for t in log),   # what the model saw, for the citation check later
        }, ensure_ascii=False) + "\n")
        counts[split][group] += 1
        if i % 50 == 0:
            print(f"  {i}/{len(truth)} cases", flush=True)
    for f in files.values():
        f.close()

    for split in ("train", "eval"):
        print(f"{split}: {sum(counts[split].values())} cases  " + ", ".join(f"{g} {counts[split][g]}" for g in GROUPS))
    print(f"-> {OUT / 'train_cases.jsonl'} and {OUT / 'eval_cases.jsonl'}")


if __name__ == "__main__":
    main()
