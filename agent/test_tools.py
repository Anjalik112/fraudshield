"""Quick checks of the investigator tools. Run from the project folder:  python -m pytest agent -q"""
import json

import pytest

from tools import Investigator


@pytest.fixture(scope="module")
def inv():
    return Investigator()


def test_case_is_consistent(inv):
    c = inv.get_case("C001")
    assert c["n_transfers"] == len(c["transfers"]) and c["n_transfers"] >= 2
    assert all(t["flagged"] for t in c["transfers"])
    assert {t["src"] for t in c["transfers"]} <= set(c["accounts"])


def test_history_counts_match(inv):
    a = inv.get_case("C003")["accounts"][0]
    h = inv.account_history(a)
    assert h["n_in"] + h["n_out"] - h["self_transfers"] >= len(h["transfers_flagged_first"])
    assert "C003" in h["cases"]


def test_explanation_matches_stored_score(inv):
    t = inv.get_case("C003")["transfers"][0]
    e = inv.explain_transfer(t["txn_id"])
    assert abs(e["model_score"] - t["model_score"]) < 1e-3 and e["flagged"]
    assert len(e["top_reasons"]) == 6


def test_typology_evidence_belongs_to_case(inv):
    ids = {t["txn_id"] for t in inv.get_case("C001")["transfers"]}
    for p in inv.match_typology("C001")["patterns_found"]:
        assert set(p.get("evidence", [])) <= ids


def test_tools_never_read_labels(inv):
    import inspect
    import tools
    assert "ground_truth" not in inspect.getsource(tools.Investigator)


def test_errors_are_messages_not_crashes(inv):
    assert "error" in inv.get_case("C999")
    assert "error" in inv.explain_transfer("T1")
    assert "error" in inv.account_history("nope")
    json.dumps(inv.expand_network(inv.get_case("C001")["accounts"][0]))  # serialisable


# ---------------------------------------------------------------- agent plumbing (scripted fake LLM)
def _call(i, name, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_agent_flow_with_fake_llm(inv):
    from agent import investigate_case
    from llm import LLM
    c = inv.get_case("C003")
    t0, acc = c["transfers"][0], c["accounts"][0]
    good = {"case_id": "C003", "decision": "file_SAR", "risk": "high", "typology": "fan-in", "summary": "s",
            "evidence": [{"claim": f"{t0['src']} sent {t0['amount']}", "txn_ids": [t0["txn_id"]], "accounts": [acc]}]}
    bad = dict(good, evidence=[{"claim": "sent 123456.78", "txn_ids": ["T999999999"], "accounts": []}])
    script = [
        {"role": "assistant", "tool_calls": [_call(1, "get_case", case_id="C003"), _call(2, "match_typology", case_id="C003")]},
        {"role": "assistant", "tool_calls": [_call(3, "explain_transfer", txn_id=t0["txn_id"])]},
        {"role": "assistant", "content": "done"},
        {"role": "assistant", "content": json.dumps(bad)},    # made-up transaction and amount...
        {"role": "assistant", "content": json.dumps(good)},   # ...caught by the verifier and fixed
    ]
    res = investigate_case("C003", inv=inv, llm=LLM(script=script))
    assert [t for t, _ in res["tool_calls"]] == ["get_case", "match_typology", "explain_transfer"]
    assert res["revisions"] == 1 and res["problems_left"] == []
    assert res["awaiting_approval"]                            # a SAR waits for a human
    res2 = investigate_case("C003", inv=inv, llm=LLM(script=[dict(m) for m in script]), approve=True)
    assert res2["approval"] == "approved"


def test_verifier_catches_inventions():
    from agent import check_report
    log = [{"tool": "get_case", "args": {}, "result": {"transfers": [{"txn_id": "T4500000", "amount": 15362.86}]}}]
    ok = {"decision": "monitor", "evidence": [{"claim": "T4500000 moved 15,362.86", "txn_ids": ["T4500000"]}]}
    assert check_report(ok, log, "C001") == []
    bad = {"decision": "arrest", "evidence": [{"claim": "T4511111 moved 99,999.00 to C077"}]}
    p = check_report(bad, log, "C001")
    assert len(p) == 4  # bad decision, unknown transaction, unknown amount, unknown case


def test_verifier_ignores_dates_and_round_estimates():
    from agent import check_report
    log = [{"tool": "x", "args": {}, "result": {}, "seen": "T4500000|09-09 11:13|A>B|13717.1 US Dollar"}]
    rep = {"decision": "monitor", "evidence": [{"claim": "active since 2022\u201109\u201101; over $100,000 moved; 13,717.10 in T4500000"}]}
    assert check_report(rep, log, "C001") == []
    rep["evidence"][0]["claim"] += "; total 123,456.70"
    assert len(check_report(rep, log, "C001")) == 1


def test_alert_statistics(inv):
    s = inv.alert_statistics("C003")
    assert 0 <= s["hit_rate"] <= 1 and s["past_cases"] >= 10 and "7-8 Sep" in s["compared_with"]
    assert inv.alert_statistics("C999").get("error")


# ---------------------------------------------------------------- Bedrock provider (no network)
def test_converse_translation_keeps_tool_turns_paired():
    from llm import _to_converse
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "Investigate case C003."},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "get_case", "arguments": '{"case_id": "C003"}'}},
                {"id": "t2", "type": "function", "function": {"name": "alert_statistics", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "case data"},
            {"role": "tool", "tool_call_id": "t2", "content": "stats"}]
    system, conv = _to_converse(msgs)
    assert system == [{"text": "sys"}]
    assert [m["role"] for m in conv] == ["user", "assistant", "user"]       # strictly alternating
    assert [c["toolUse"]["toolUseId"] for c in conv[1]["content"]] == ["t1", "t2"]
    assert conv[1]["content"][0]["toolUse"]["input"] == {"case_id": "C003"}
    assert [c["toolResult"]["toolUseId"] for c in conv[2]["content"]] == ["t1", "t2"]   # both results in one turn


def test_provider_defaults_and_names(monkeypatch):
    from llm import LLM
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert LLM(provider="bedrock").model == "openai.gpt-oss-120b-1:0"
    assert LLM(provider="bedrock", model="openai.gpt-oss-20b-1:0").name == "bedrock-gpt-oss-20b"
    assert LLM(provider="bedrock", model="us.anthropic.claude-haiku-4-5-20251001-v1:0").name.startswith("bedrock-claude-haiku")
    assert LLM(provider="groq").model == "openai/gpt-oss-120b"


def test_groq_model_name_is_translated_for_bedrock(monkeypatch):
    from llm import LLM
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    assert LLM(provider="bedrock").model == "openai.gpt-oss-20b-1:0"
    assert LLM(provider="groq").model == "openai/gpt-oss-20b"
