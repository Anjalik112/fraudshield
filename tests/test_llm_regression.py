"""The LLM regression gate passes for the deployed model and fails for the regressions it is meant to catch."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import regression_gate as G  # noqa: E402

CASES, CANDIDATE, REFERENCE = (G.load(G.FIX / f) for f in ("cases.jsonl", "candidate.jsonl", "reference.jsonl"))


def with_decisions(change):
    """A copy of the candidate answers with some decisions changed."""
    out = {}
    for cid, p in CANDIDATE.items():
        rep = G.parse(p["text"])
        if not rep.get("parse_error") and change(CASES[cid]):
            rep["decision"] = "file_SAR"
        out[cid] = {"case_id": cid, "text": json.dumps(rep)}
    return out


def test_deployed_model_passes():
    m = G.run()
    assert G.failures(m) == [], m


def test_broken_merge_is_caught():
    # what the first vLLM merge did: escalate every lone alert, like the untrained base model.
    # Accuracy alone would let it through (42/72 here; the real broken merge scored 44/72):
    # only the comparison with the trained model's decisions catches it.
    m = G.measure(CASES, with_decisions(lambda c: c["group"].startswith("lone alert")), REFERENCE)
    bad = G.failures(m)
    assert m["correct"] >= G.LIMITS["min_correct"]
    assert any("trained model" in b for b in bad)


def test_truncated_reports_are_caught():
    broken = dict(CANDIDATE)
    for cid in list(broken)[:5]:
        broken[cid] = {"case_id": cid, "text": broken[cid]["text"][:200]}   # cut off mid-JSON
    assert any("invalid JSON" in b for b in G.failures(G.measure(CASES, broken, REFERENCE)))
