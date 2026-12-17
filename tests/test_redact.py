"""redact_unverified must remove exactly what check_report flags, and nothing else."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from score_preds import AGENT  # noqa: E402  (agent/agent.py by path, not the Space's copy)

NOT_VERIFIED_AMOUNT, NOT_VERIFIED_ID = AGENT.NOT_VERIFIED_AMOUNT, AGENT.NOT_VERIFIED_ID
check_report, redact_unverified = AGENT.check_report, AGENT.redact_unverified

SEEN = [{"seen": '{"case_id":"C010","txns":["T12345|09-09 12:36|0110_80CE474D0>011_800924840|561,856.66 EUR|ACH"]}'}]


def report(text, ids=("T12345",)):
    return {"case_id": "C010", "decision": "file_SAR", "summary": text,
            "evidence": [{"claim": text, "txn_ids": list(ids)}], "red_flags_against": []}


def flagged(rep):
    return [p for p in check_report(rep, SEEN, "C010") if "does not" in p]


def test_clean_report_is_unchanged():
    rep = report("T12345 sent 561,856.66 EUR to 011_800924840 on 2022-09-09, over 1,000,000 in total.")
    out, n = redact_unverified(rep, SEEN, "C010")
    assert n == 0 and out == rep and not flagged(out)


def test_invented_amount_and_ids_are_replaced():
    rep = report("T12345 and T99999 moved 561,856.66 and 1,210,357.17 EUR from 999_ABCDEF012 (see C777).",
                 ids=("T12345", "T99999"))
    assert len(flagged(rep)) == 5                   # the amount is listed once per field it appears in
    out, n = redact_unverified(rep, SEEN, "C010")
    assert n == 9                                   # summary and claim hold 4 each, the txn_ids list 1
    assert not flagged(out)
    assert "561,856.66" in out["summary"] and "T12345" in out["summary"]
    assert NOT_VERIFIED_AMOUNT in out["summary"] and NOT_VERIFIED_ID in out["summary"]
    assert out["decision"] == "file_SAR"


def test_dates_and_years_are_not_amounts():
    out, n = redact_unverified(report("Between 2022-09-09 12:36 and 09-10 16:47 in 2022."), SEEN, "C010")
    assert n == 0
