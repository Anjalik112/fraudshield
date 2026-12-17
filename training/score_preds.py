"""LLM training, Step 5: score the fine-tuned and base models on the 72 held-out cases.

Run (from the project folder), after the Kaggle notebook:
    python training/score_preds.py

Reads:
    training/data/eval_cases.jsonl                    the 72 held-out cases (never used in training)
    training/data/preds_base.jsonl, preds_ft.jsonl    answers from training/finetune_qlora.ipynb
    training/data/preds_ft_loop.jsonl                 (optional) drafts + rewrites from training/verify_loop.ipynb;
                                                      also scored after agent.redact_unverified (last line of defence)
    reports/eval_v3/bedrock-gpt-oss-120b_cases.csv    rule, one-prompt gpt-oss-120b and agent on the same 72 cases

Scores every answer the same way eval_v3.py does: the decision must match the label (file_SAR for laundering,
close or monitor for not laundering), and agent.check_report looks for cited transactions, accounts or amounts
that never appeared in the tool results. Writes reports/finetune/summary.md.
"""
import importlib.util
import json
import re
import sys
from math import comb, sqrt
from pathlib import Path

import pandas as pd

AGENT_DIR = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(AGENT_DIR))


def load_agent():
    """agent/agent.py by its path. In CI, tests/test_api.py puts space/ (the Space's older copy of the agent) on the
    path first, so a plain `import agent` can pick up the wrong file."""
    spec = importlib.util.spec_from_file_location("fraudshield_agent", AGENT_DIR / "agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AGENT = load_agent()
check_report, redact_unverified = AGENT.check_report, AGENT.redact_unverified

DATA = Path("training/data")
OUT = Path("reports/finetune")
GROUPS = ["ring, laundering", "ring, not laundering", "lone alert, laundering", "lone alert, not laundering"]


def parse(text):
    """The report JSON from a model answer (may be wrapped in ``` fences or have text around it)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {"parse_error": True}
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {"parse_error": True}


def correct(decision, laundering):
    return decision == "file_SAR" if laundering else decision in ("close", "monitor")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired right/wrong lists. Returns (a right b wrong, b right a wrong, p)."""
    ab = sum(x and not y for x, y in zip(a, b))
    ba = sum(y and not x for x, y in zip(a, b))
    n, k = ab + ba, min(ab, ba)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return ab, ba, p


def score(name, path, cases, text_key="text", tokens_key="new_tokens", redact=False):
    preds = {json.loads(l)["case_id"]: json.loads(l) for l in open(path, encoding="utf-8")}
    rows = []
    for c in cases:
        p = preds.get(c["case_id"])
        rep = parse(p[text_key]) if p else {"parse_error": True}
        replaced = 0
        if redact and not rep.get("parse_error"):
            rep, replaced = redact_unverified(rep, [{"seen": c["seen"]}], c["case_id"])
        problems = check_report(rep, [{"seen": c["seen"]}], c["case_id"])
        rows.append({"case_id": c["case_id"], "group": c["group"], "method": name,
                     "decision": rep.get("decision", "none"),
                     "correct": correct(rep.get("decision"), c["laundering"]),
                     "parse_error": bool(rep.get("parse_error")),
                     "invented": any("does not appear" in x or "does not match" in x for x in problems),
                     "new_tokens": p[tokens_key] if p else 0, "replaced": replaced})
    return pd.DataFrame(rows)


def main():
    cases = [json.loads(l) for l in open(DATA / "eval_cases.jsonl", encoding="utf-8")]
    frames = [score("Qwen2.5-3B base", DATA / "preds_base.jsonl", cases),
              score("Qwen2.5-3B fine-tuned (QLoRA)", DATA / "preds_ft.jsonl", cases)]
    loop = DATA / "preds_ft_loop.jsonl"
    if loop.exists():
        frames += [score("Fine-tuned, 1,500-token limit (draft)", loop, cases, "draft_text", "draft_tokens"),
                   score("Fine-tuned + citation check and one rewrite", loop, cases),
                   score("... + unverified amounts and IDs replaced", loop, cases, redact=True)]
    served = sorted(p.stem.removeprefix("preds_vllm_") for p in DATA.glob("preds_vllm_*.jsonl"))
    served.sort(key=lambda t: t != "fp16")                         # fp16 first, then the quantized runs
    for tag in served:
        bench = DATA / f"bench_{tag}.json"
        quant = json.loads(bench.read_text())["quantization"] if bench.exists() else tag
        quant = "fp16" if quant.startswith("none") else quant
        frames.append(score(f"vLLM {quant}: check + one rewrite", DATA / f"preds_vllm_{tag}.jsonl", cases))
    v3 = pd.read_csv("reports/eval_v3/bedrock-gpt-oss-120b_cases.csv")
    names = {"rule": "Rule (no LLM)", "baseline": "gpt-oss-120b, same prompt (the teacher)",
             "agent": "gpt-oss-120b agent (tools + verifier)"}
    for m, label in names.items():
        d = v3[v3.method == m].copy()
        d["method"] = label
        d["parse_error"] = False
        d["invented"] = d["final_problems"] > 0 if m != "rule" else False
        frames.append(d[["case_id", "group", "method", "decision", "correct", "parse_error", "invented"]])
    df = pd.concat(frames, ignore_index=True)
    df["correct"] = df["correct"].astype(bool)
    order = [f["method"].iloc[0] for f in frames]

    lines = ["# Fine-tuned small model vs the teacher, the agent and the rule (72 held-out cases)", "",
             "| Method | Correct decisions (95% CI) | " + " | ".join(GROUPS) +
             " | Invalid JSON | Reports citing something never seen |",
             "|---" * (4 + len(GROUPS)) + "|"]
    for m in order:
        d = df[df.method == m]
        k, n = int(d.correct.sum()), len(d)
        lo, hi = wilson(k, n)
        groups = " | ".join(f"{int(d[d.group == g].correct.sum())}/{int((d.group == g).sum())}" for g in GROUPS)
        lines.append(f"| {m} | {k}/{n} ({k / n:.0%}, {lo:.0%}–{hi:.0%}) | {groups} | "
                     f"{int(d.parse_error.sum())} | {int(d.invented.sum())} |")

    ft = df[df.method == order[1]].set_index("case_id").correct
    lines += ["", "Paired comparisons with the fine-tuned model (McNemar, exact):", ""]
    for m in order:
        if m == order[1]:
            continue
        other = df[df.method == m].set_index("case_id").correct.reindex(ft.index)
        a, b, p = mcnemar(list(ft), list(other))
        lines.append(f"- vs {m}: fine-tuned right and it wrong on {a}, the reverse on {b} (p = {p:.3f})")
    if loop.exists():
        rs = [json.loads(l) for l in open(loop, encoding="utf-8")]
        secs = sorted(r["draft_seconds"] for r in rs)
        lines += ["", f"Citation check loop: {sum(bool(r['draft_problems']) for r in rs)} of {len(rs)} drafts had "
                  f"problems; {sum(r['revised'] for r in rs)} were rewritten once; "
                  f"{sum(bool(r['final_problems']) for r in rs)} still had problems after the rewrite. "
                  f"Replacing what the check flags touched {int((df.replaced > 0).sum())} reports "
                  f"({int(df.replaced.sum())} replacements) and changed no decision. "
                  f"Median draft time {secs[len(secs) // 2]:.0f} s per case on a T4 (batch of 4, 4-bit, no serving engine)."]
    speed = [(t, json.loads((DATA / f"bench_{t}.json").read_text())) for t in served if (DATA / f"bench_{t}.json").exists()]
    if speed:
        med = lambda xs: sorted(xs)[len(xs) // 2]
        lines += ["", "Serving speed on one free T4 (Qwen2.5-3B fine-tuned, prompts ~2,500-3,500 tokens, reports up to 1,500):", "",
                  "| Setup | One request: first token | One request: whole report | Decode speed | All 72 drafts | Throughput |",
                  "|---|---|---|---|---|---|"]
        if loop.exists():
            lines.append(f"| transformers + 4-bit, batches of 4 (verify_loop.ipynb) | – | – | – | "
                         f"{sum(r['draft_seconds'] for r in rs) / 60:.0f} min | "
                         f"{sum(r['draft_tokens'] for r in rs) / sum(r['draft_seconds'] for r in rs):.0f} tok/s |")
        for t, b in speed:
            lat = b["latency"]
            lines.append(f"| vLLM, {'fp16' if b['quantization'].startswith('none') else b['quantization']} | {med([x['first_token_s'] for x in lat]):.2f} s | "
                         f"{med([x['total_s'] for x in lat]):.1f} s | {med([x['decode_tok_per_s'] for x in lat]):.0f} tok/s | "
                         f"{b['batch_72_s'] / 60:.1f} min | {b['batch_tok_per_s']:.0f} tok/s |")
        lines.append("")
        lines.append("Single-request figures are medians over 8 cases; \"all 72\" submits every case at once.")
    lines += ["", "Notes:", "- The training set has no innocent rings (all 9 are in the eval set), so that group tests "
              "something the model never saw.",
              "- The teacher was shown the correct decision while writing the training reports; reports that "
              "named it, got the decision wrong or cited anything unseen were thrown away."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(OUT / "cases.csv", index=False)
    print("\n".join(lines))
    print(f"\n-> {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
