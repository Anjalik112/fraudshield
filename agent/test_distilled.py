"""The distilled 3B model's report path (agent.distilled_report) with a scripted LLM: draft -> check -> one rewrite ->
unverified values replaced. Run from the project folder:  python -m pytest agent -q"""
import importlib.util
import json
from pathlib import Path

import pytest

# agent.py by its path under its own name: tests/test_api.py imports the Space's copy as `agent`
_spec = importlib.util.spec_from_file_location("fraudshield_agent_distilled", Path(__file__).with_name("agent.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


@pytest.fixture(scope="module")
def inv():
    return A.Investigator()


def answer(**report):
    base = {"decision": "file_SAR", "risk": "high", "typology": "fan-in", "summary": "", "evidence": [],
            "red_flags_against": [], "next_steps": []}
    return {"role": "assistant", "content": json.dumps({**base, **report})}


def test_prompt_is_the_training_prompt(inv):
    messages, log = A.bundle_prompt(inv, "C001")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == A.SYSTEM and messages[1]["content"].endswith(A.REPORT_PROMPT)
    assert [t["tool"] for t in log][:3] == ["get_case", "alert_statistics", "match_typology"]
    assert log[-1]["tool"] == "explain_transfer"


def test_clean_draft_needs_no_rewrite(inv):
    llm = A.LLM(script=[answer(summary="Several flagged transfers in one case.",
                               evidence=[{"claim": "flagged transfers", "txn_ids": [], "accounts": []}])])
    r = A.distilled_report("C001", inv=inv, llm=llm)
    assert r["revisions"] == 0 and r["replaced"] == 0 and r["problems_left"] == []
    assert r["report"]["decision"] == "file_SAR"


def test_invented_values_are_rewritten_then_replaced(inv):
    bad = answer(summary="Moved 9,876,543.21 USD through T99999999.",
                 evidence=[{"claim": "9,876,543.21 USD via T99999999", "txn_ids": ["T99999999"], "accounts": []}])
    llm = A.LLM(script=[bad, bad])                      # the rewrite repeats the mistake, as the 3B model often did
    r = A.distilled_report("C001", inv=inv, llm=llm)
    assert r["first_draft_problems"] and r["revisions"] == 1 and r["replaced"] > 0
    assert not [p for p in r["problems_left"] if "does not" in p]
    text = json.dumps(r["report"])
    assert "9,876,543.21" not in text and "T99999999" not in text and A.NOT_VERIFIED_AMOUNT in text
    assert r["report"]["decision"] == "file_SAR"          # the decision is never changed


def test_invalid_json_gets_one_rewrite(inv):
    good = answer(decision="close", evidence=[{"claim": "no pattern", "txn_ids": [], "accounts": []}])
    llm = A.LLM(script=[{"role": "assistant", "content": '{"decision": "file_SAR", "summary": "cut off'}, good])
    r = A.distilled_report("C001", inv=inv, llm=llm)
    assert r["first_draft_problems"] == ["the report was not valid JSON"]
    assert r["revisions"] == 1 and r["report"]["decision"] == "close"
