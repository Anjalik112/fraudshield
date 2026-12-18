"""Phase 4, Step 3: the AI fraud investigator (LangGraph).

Run (from the project folder):   python agent/agent.py C003
                                 python agent/agent.py C003 --approve      (analyst signs off a SAR)
                                 python agent/agent.py C003 --distilled    (the self-hosted 3B model, Phase 6)

    investigate --(tool calls)--> tools --> investigate ...   (at most MAX_TOOL_CALLS)
         |
    write_report --> verify --(problems, first time)--> write_report
                        |
                   (decision = file_SAR) --> analyst_approval (pauses for a human) --> END

The verifier is plain code, not another LLM: every transaction, account and case the report cites,
and every amount it quotes, must appear in what the tools actually returned. A report that cites
something the agent never saw is sent back once with the list of problems.
"""
import json
import re
import sys
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

sys.path.insert(0, str(Path(__file__).parent))
from llm import LLM, parse_json  # noqa: E402
from tools import TOOL_DOCS, Investigator  # noqa: E402

MAX_TOOL_CALLS = 5
VIEW_CHARS = 1800   # each tool result the LLM sees is cut to this (Groq free tier: ~8k tokens/minute)
DECISIONS = ("file_SAR", "monitor", "close")

SYSTEM = f"""You are an anti-money-laundering investigator at a bank. The transaction monitoring model
flagged some transfers on 9-10 Sep 2022 and grouped them into a case. Investigate the case with the
tools, then stop calling tools. You can make at most {MAX_TOOL_CALLS} tool calls.

How to investigate:
- Start with get_case and alert_statistics (how often past alerts like this one were confirmed
  laundering: the base rate). Then look for evidence that moves you away from that base rate.
- match_typology shows laundering shapes (fan-in, fan-out, cycle, scatter-gather, pass-through).
- account_history and expand_network show whether the accounts behave like ordinary customers or
  businesses (long steady history, many unflagged counterparties) or like pass-through accounts.
- explain_transfer shows why the model flagged a transfer.
- Amounts are in many currencies; never add amounts of different currencies together.
How to decide:
- file_SAR: the base rate is high (above about 60%) and nothing you found points to ordinary business,
  or you found a clear laundering shape. A report is a request for review, not a conviction.
- close: the base rate is low (below about 30%) and you found no laundering shape or suspicious links.
- monitor: only when strong evidence points both ways. Do not use it as a safe default.
Base every statement on tool results only."""

REPORT_PROMPT = """Write the case report as JSON with exactly these keys:
{"case_id": str,
 "decision": "file_SAR" | "monitor" | "close",
 "risk": "high" | "medium" | "low",
 "typology": short name of the laundering pattern, or "none",
 "summary": 3-5 sentences for a compliance officer,
 "evidence": [{"claim": one factual sentence, "txn_ids": [...], "accounts": [...]}],   (3-6 items)
 "red_flags_against": [things that suggest the activity may be legitimate],
 "next_steps": [what a human analyst should do next]}
Rules: decide as described in your instructions (file_SAR / close / monitor) and say in the summary how
the base rate and your findings led to the decision. Cite only transaction IDs (T...), accounts and
amounts that appear in the tool results above; copy amounts exactly. Output only the JSON."""


def tool_schemas():
    params = {
        "get_case": {"case_id": "case ID like C003"},
        "account_history": {"account": "account ID"},
        "explain_transfer": {"txn_id": "transaction ID like T4368388"},
        "expand_network": {"account": "account ID"},
        "match_typology": {"case_id": "case ID like C003"},
        "alert_statistics": {"case_id": "case ID like C003"},
    }
    return [{"type": "function", "function": {
        "name": n, "description": TOOL_DOCS[n],
        "parameters": {"type": "object", "properties": {k: {"type": "string", "description": d} for k, d in p.items()},
                       "required": list(p)}}} for n, p in params.items()]


class State(TypedDict, total=False):
    case_id: str
    messages: list
    tool_log: list
    report: dict
    problems: list
    first_problems: list
    revisions: int
    approval: str


def build_graph(inv: Investigator, llm: LLM, checkpointer=None):
    tools = tool_schemas()

    def investigate(s: State):
        msgs = s.get("messages") or [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": f"Investigate case {s['case_id']}."}]
        used = len(s.get("tool_log", []))
        if used >= MAX_TOOL_CALLS:
            return {"messages": msgs}
        m = llm.chat(msgs, tools=tools)
        m.setdefault("role", "assistant")
        return {"messages": msgs + [m]}

    def run_tools(s: State):
        msgs, log = list(s["messages"]), list(s.get("tool_log", []))
        for call in s["messages"][-1]["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                result = getattr(inv, name)(**args) if name in TOOL_DOCS else {"error": f"unknown tool {name}"}
            except Exception as e:  # a bad argument becomes a message the model can react to
                args, result = {}, {"error": f"{type(e).__name__}: {e}"}
            if len(log) >= MAX_TOOL_CALLS:
                result = {"error": "tool budget used up; write the report now"}
            seen = view(result)
            log.append({"tool": name, "args": args, "result": result, "seen": seen})
            msgs.append({"role": "tool", "tool_call_id": call["id"], "content": seen})
            print(f"  -> {name}({', '.join(map(str, args.values()))})  [{len(seen)} chars]", flush=True)
        return {"messages": msgs, "tool_log": log}

    def after_investigate(s: State):
        return "tools" if s["messages"][-1].get("tool_calls") else "write_report"

    def write_report(s: State):
        msgs = s["messages"]
        prompt = REPORT_PROMPT
        if s.get("problems"):
            prompt += "\n\nYour previous report had these problems; fix them:\n- " + "\n- ".join(s["problems"])
        m = llm.chat(_flatten(msgs) + [{"role": "user", "content": prompt}], json_mode=True)
        try:
            report = parse_json(m.get("content"))
        except Exception:
            report = {"case_id": s["case_id"], "decision": "monitor", "risk": "medium",
                      "summary": "The report could not be parsed.", "evidence": [], "parse_error": True}
        return {"report": report, "revisions": s.get("revisions", 0) + (1 if s.get("problems") else 0)}

    def verify(s: State):
        p = check_report(s["report"], s.get("tool_log", []), s["case_id"])
        return {"problems": p, **({} if s.get("revisions", 0) else {"first_problems": p})}

    def after_verify(s: State):
        if s["problems"] and s.get("revisions", 0) < 1:
            return "write_report"
        return "analyst_approval" if s["report"].get("decision") == "file_SAR" else END

    def analyst_approval(s: State):
        answer = interrupt({"question": "File this suspicious activity report?", "case_id": s["case_id"],
                            "summary": s["report"].get("summary")})
        return {"approval": "approved" if str(answer).lower() in ("yes", "approve", "approved", "y") else "rejected"}

    g = StateGraph(State)
    g.add_node("investigate", investigate)
    g.add_node("tools", run_tools)
    g.add_node("write_report", write_report)
    g.add_node("verify", verify)
    g.add_node("analyst_approval", analyst_approval)
    g.set_entry_point("investigate")
    g.add_conditional_edges("investigate", after_investigate, {"tools": "tools", "write_report": "write_report"})
    g.add_edge("tools", "investigate")
    g.add_edge("write_report", "verify")
    g.add_conditional_edges("verify", after_verify,
                            {"write_report": "write_report", "analyst_approval": "analyst_approval", END: END})
    g.add_edge("analyst_approval", END)
    return g.compile(checkpointer=checkpointer)


def _flatten(msgs):
    """Tool-call turns as plain text, so the report call needs no tool schema."""
    out = []
    for m in msgs:
        if m["role"] == "tool":
            out.append({"role": "user", "content": "TOOL RESULT:\n" + m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            calls = ", ".join(f"{c['function']['name']}({c['function'].get('arguments', '')})" for c in m["tool_calls"])
            out.append({"role": "assistant", "content": (m.get("content") or "") + f"\n[called {calls}]"})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


# ------------------------------------------------------------------ compact view of tool results
def _row(t):
    """A transfer as one short line: id|time|from>to|amount currency|format|score(*=flagged)."""
    score = "" if t.get("model_score") is None else f"|{t['model_score']:.3f}{'*' if t.get('flagged') else ''}"
    return f"{t['txn_id']}|{t['time'][5:]}|{t['src']}>{t['dst']}|{t['amount']} {t['currency']}|{t['format']}{score}"


def _shrink(x, n_list):
    if isinstance(x, dict):
        return {k: _shrink(v, n_list) for k, v in x.items() if v not in (None, [], "") and k != "truncated"}
    if isinstance(x, list):
        items = [_row(i) if isinstance(i, dict) and "txn_id" in i and "src" in i else _shrink(i, n_list) for i in x]
        return items[:n_list] + ([f"(+{len(items) - n_list} more)"] if len(items) > n_list else [])
    if isinstance(x, float):
        return round(x, 3) if abs(x) < 100 else round(x, 2)
    return x


def view(result, limit=VIEW_CHARS):
    """The tool result as the LLM sees it: compact, with long lists cut until it fits the limit."""
    for n in (25, 15, 10, 7, 5, 3, 2):
        text = json.dumps(_shrink(result, n), separators=(",", ":"), default=str)
        if len(text) <= limit:
            return text
    return text[:limit] + "...(cut)"


# ------------------------------------------------------------------ verifier
ID_TXN, ID_CASE = re.compile(r"\bT\d{4,}\b"), re.compile(r"\bC\d{3}\b")
ID_ACC = re.compile(r"\b\d{3,}_[0-9A-F]{9}\b")
DATE = re.compile(r"\b20\d\d-\d\d-\d\d(?:[ T]\d\d:\d\d)?\b|\b\d\d-\d\d \d\d:\d\d\b")


def _rough(x):
    """True for round figures like 100,000 or 6,900,000 (at most 2 significant digits)."""
    digits = x.replace(",", "").split(".")[0].rstrip("0")
    return "." not in x and len(digits) <= 2


NUM = re.compile(r"\d[\d,]*\.\d+|\d{1,3}(?:,\d{3})+|\d{4,}")


def _seen(tool_log):
    # only what the LLM actually saw counts as evidence
    blob = " ".join(t.get("seen") or json.dumps(t["result"], default=str) for t in tool_log)
    nums = set()
    for x in NUM.findall(blob):
        try:
            nums.add(float(x.replace(",", "")))
        except ValueError:
            pass
    return blob, nums


def check_report(report, tool_log, case_id):
    """List of problems: cited IDs or amounts that never appeared in a tool result, or a malformed report."""
    problems = []
    if report.get("parse_error"):
        return ["the report was not valid JSON"]
    if report.get("decision") not in DECISIONS:
        problems.append(f"decision must be one of {DECISIONS}")
    if not report.get("evidence"):
        problems.append("no evidence items")
    blob, nums = _seen(tool_log)
    text = json.dumps({k: report.get(k) for k in ("summary", "evidence", "red_flags_against")}, default=str,
                      ensure_ascii=False)
    text = DATE.sub(" ", re.sub(r"[\u2010-\u2015\u2212]", "-", text))   # dates are not amounts; odd dashes -> "-"
    for t in sorted(set(ID_TXN.findall(text))):
        if t not in blob:
            problems.append(f"transaction {t} does not appear in any tool result")
    for a in sorted(set(ID_ACC.findall(text))):
        if a not in blob:
            problems.append(f"account {a} does not appear in any tool result")
    for c in sorted(set(ID_CASE.findall(text)) - {case_id}):
        if c not in blob:
            problems.append(f"case {c} does not appear in any tool result")
    for x in NUM.findall(re.sub(ID_ACC, "", re.sub(ID_TXN, "", text))):
        v = float(x.replace(",", ""))
        if _rough(x):
            continue  # "over 100,000", "about 7,000,000": a rounded estimate, not a cited figure
        if v >= 1000 and not any(abs(v - n) <= max(0.01, 0.005 * n) for n in nums) and not (2000 <= v <= 2100):
            problems.append(f"amount {x} does not match any amount in the tool results")
    return problems


NOT_VERIFIED_AMOUNT, NOT_VERIFIED_ID = "[amount not verified]", "[ID not verified]"


def redact_unverified(report, tool_log, case_id):
    """A copy of the report where every ID or amount that check_report would flag is replaced by a marker.

    The last line of defence after the rewrite: nothing the model never saw reaches the analyst, and the
    decision is left as it is. Returns (report, number of replacements).
    """
    blob, nums = _seen(tool_log)
    count = 0

    def fix(s):
        nonlocal count
        before, original = count, s
        s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
        keep = []                                   # dates and verified IDs, hidden while amounts are checked

        def hide(m):
            keep.append(m.group(0))
            return chr(0xE000 + len(keep) - 1)

        def ids(rx, ok):
            def sub(m):
                nonlocal count
                if ok(m.group(0)):
                    return hide(m)
                count += 1
                return NOT_VERIFIED_ID
            return lambda text: rx.sub(sub, text)

        s = DATE.sub(hide, s)
        s = ids(ID_TXN, lambda x: x in blob)(s)
        s = ids(ID_ACC, lambda x: x in blob)(s)
        s = ids(ID_CASE, lambda x: x == case_id or x in blob)(s)

        def amount(m):
            nonlocal count
            x = m.group(0)
            v = float(x.replace(",", ""))
            if _rough(x) or v < 1000 or 2000 <= v <= 2100 or any(abs(v - n) <= max(0.01, 0.005 * n) for n in nums):
                return x
            count += 1
            return NOT_VERIFIED_AMOUNT

        s = NUM.sub(amount, s)
        if count == before:
            return original                         # nothing to replace: leave the text exactly as written
        return re.sub("[\ue000-\uf8ff]", lambda m: keep[ord(m.group(0)) - 0xE000], s)

    def walk(x):
        if isinstance(x, str):
            return fix(x)
        if isinstance(x, list):
            return [walk(i) for i in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    out = dict(report)
    for k in ("summary", "evidence", "red_flags_against"):
        if k in out:
            out[k] = walk(out[k])
    return out, count


def citations(report):
    text = json.dumps(report, default=str)
    return len(set(ID_TXN.findall(text)) | set(ID_ACC.findall(text)))


# ---------------------------------------------------------------------- distilled small model (Phase 6)
def bundle_prompt(inv, case_id):
    """A fixed bundle of tool results pasted into one prompt. Must stay identical to bundle_prompt in
    training/build_dataset.py and baseline() in agent/eval_v3.py: it is the prompt the 3B model was trained on."""
    import pandas as pd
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


def distilled_report(case_id, inv=None, llm=None, max_tokens=1500):
    """The report from the distilled 3B model, as evaluated in training/verify_loop.ipynb and serve_vllm.ipynb:
    one prompt -> draft -> citation check -> one rewrite with the problem list -> anything still unverified is
    replaced by a marker. No tool calling: the small model was trained on the one-prompt bundle.
    Serve the model with vLLM and set LLM_PROVIDER=local (see agent/llm.py)."""
    inv = inv or Investigator()
    llm = llm or LLM()
    messages, log = bundle_prompt(inv, case_id)

    def draft(msgs):
        content = llm.chat(msgs, max_tokens=max_tokens).get("content") or ""
        try:
            return parse_json(content)
        except ValueError:
            return {"decision": "monitor", "parse_error": True}

    report = draft(messages)
    first = problems = check_report(report, log, case_id)
    revisions = 0
    if problems:
        retry = [dict(m) for m in messages]
        retry[1]["content"] += "\n\nYour previous report had these problems; fix them:\n- " + "\n- ".join(problems)
        report, revisions = draft(retry), 1
        problems = check_report(report, log, case_id)
    replaced = 0
    if not report.get("parse_error"):
        report, replaced = redact_unverified(report, log, case_id)
        problems = check_report(report, log, case_id)
    return {"case_id": case_id, "report": report, "first_draft_problems": first, "problems_left": problems,
            "revisions": revisions, "replaced": replaced, "tool_calls": [t["tool"] for t in log],
            "usage": llm.usage.as_dict()}


def investigate_case(case_id, inv=None, llm=None, approve=None):
    inv = inv or Investigator()
    llm = llm or LLM()
    graph = build_graph(inv, llm, MemorySaver())
    cfg = {"configurable": {"thread_id": case_id}, "recursion_limit": 60}
    out = graph.invoke({"case_id": case_id, "tool_log": [], "revisions": 0}, cfg)
    paused = "__interrupt__" in out
    if paused and approve is not None:
        out = graph.invoke(Command(resume="yes" if approve else "no"), cfg)
        paused = False
    return {"case_id": case_id, "report": out.get("report"), "problems_left": out.get("problems", []),
            "first_draft_problems": out.get("first_problems", []),
            "revisions": out.get("revisions", 0), "tool_calls": [(t["tool"], t["args"]) for t in out.get("tool_log", [])],
            "awaiting_approval": paused, "approval": out.get("approval"), "usage": llm.usage.as_dict()}


if __name__ == "__main__":
    case = sys.argv[1] if len(sys.argv) > 1 else "C003"
    if "--distilled" in sys.argv:   # the self-hosted 3B model: LLM_PROVIDER=local, vLLM running (see agent/llm.py)
        res = distilled_report(case)
        r = res["report"] or {}
        print(json.dumps(r, indent=2, ensure_ascii=False))
        print(f"\ncheck: {len(res['first_draft_problems'])} problems in the draft, {res['revisions']} rewrite, "
              f"{res['replaced']} unverified values replaced, left: {res['problems_left'] or 'none'}")
        print("usage:", res["usage"])
        sys.exit(0)
    print(f"Investigating {case} (each step prints below; Groq's free tier may pause it for a few seconds)")
    res = investigate_case(case, approve=True if "--approve" in sys.argv else None)
    r = res["report"] or {}
    print(f"\n=== {case}: {r.get('decision')} (risk {r.get('risk')}, typology {r.get('typology')}) ===")
    print(r.get("summary"))
    for e in r.get("evidence", []):
        print(" -", e.get("claim"), e.get("txn_ids", [])[:4])
    if r.get("red_flags_against"):
        print("Against:", "; ".join(r["red_flags_against"]))
    print("Next steps:", "; ".join(r.get("next_steps", [])))
    print(f"\ntools used: {[t for t, _ in res['tool_calls']]}")
    print(f"verifier: {'clean' if not res['problems_left'] else res['problems_left']} (revisions {res['revisions']})")
    if res["awaiting_approval"]:
        print("SAR drafted and waiting for analyst approval (rerun with --approve to sign off)")
    elif res["approval"]:
        print(f"analyst approval: {res['approval']}")
    print("usage:", res["usage"])
    Path("reports/agent_runs").mkdir(parents=True, exist_ok=True)
    Path(f"reports/agent_runs/{case}.json").write_text(json.dumps(res, indent=2, default=str))
