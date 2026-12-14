"""The live API with a fake LLM: routing, fallbacks, interview mode and metrics. No network needed."""
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.update(GROQ_API_KEY="test", INTERVIEW_CODE="test-code", AWS_BEARER_TOKEN_BEDROCK="test")
SPACE = Path(__file__).resolve().parents[1] / "space"
sys.path.insert(0, str(SPACE))
cwd = os.getcwd()
import fraud_api as F  # noqa: E402  (it changes directory to space/)
os.chdir(cwd)
from fastapi.testclient import TestClient  # noqa: E402
from llm import LLM, DailyLimit  # noqa: E402


class Limited(LLM):
    dead: set = set()

    def chat(self, *a, **k):
        if self.model in Limited.dead:
            raise DailyLimit("limit")
        return super().chat(*a, **k)


@pytest.fixture(scope="module")
def client():
    F.LLM = Limited
    with TestClient(F.app) as c:
        yield c


def run(c, body):
    r = c.post("/investigate", json=body)
    assert r.status_code == 200, r.text
    for _ in range(100):
        j = c.get(f"/job/{r.json()['job_id']}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_groq_then_replay(client):
    Limited.dead = set()
    j = run(client, {"case_id": "C003"})
    assert j["status"] == "done" and j["answered_by"] == {"provider": "groq", "model": "openai/gpt-oss-20b"}
    assert run(client, {"case_id": "C003"})["cached"] is True


def test_falls_back_to_second_groq_model(client):
    Limited.dead = {"openai/gpt-oss-20b"}
    assert run(client, {"case_id": "C020"})["answered_by"]["model"] == "openai/gpt-oss-120b"


def test_quota_gone_gives_saved_report_not_error(client):
    Limited.dead = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
    j = run(client, {"case_id": "C074"})
    assert j["status"] == "done" and j["answered_by"]["provider"] == "saved" and j["result"]["report"]


def test_interview_mode_needs_the_code(client):
    assert client.post("/investigate", json={"case_id": "C003", "interview_code": "wrong"}).status_code == 403
    j = run(client, {"case_id": "C003", "interview_code": "test-code"})
    assert j["answered_by"]["provider"] == "bedrock"


def test_health_never_leaks_secrets(client):
    h = client.get("/health").text
    assert "test-code" not in h and "INTERVIEW_CODE" not in h


def test_metrics_and_request_id(client):
    r = client.get("/case/C003", headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "abc123"
    m = client.get("/metrics").text
    assert 'fraudshield_http_requests_total{method="GET",route="/case/{case_id}",status="200"}' in m
    assert 'fraudshield_agent_runs_total{model="openai.gpt-oss-120b-1:0",outcome="done",provider="bedrock"}' in m
    assert 'fraudshield_fallbacks_total{kind="saved_report"}' in m


def test_case_includes_held_out_decision(client):
    d = client.get("/case/C003").json()
    dm = d["decision_model"]
    assert dm is not None and 0 <= dm["p_laundering"] <= 1 and dm["decision"] in ("file_SAR", "close")


class FakeSms:
    """Stands in for MuRIL: says 'scam' when the text contains 'kyc', else 'normal'."""
    classes = ["normal", "promo", "scam_kyc"]

    def probabilities(self, texts):
        import numpy as np
        return np.array([[0.02, 0.01, 0.97] if "kyc" in t.lower() else [0.97, 0.02, 0.01] for t in texts])

    def from_muril(self, p):
        lab = "scam" if p[2] > 0.5 else "normal"
        return {"label": lab, "scam_type": "kyc" if lab == "scam" else "", "confidence": float(max(p))}


def test_sms_confirm_routing(client, monkeypatch):
    import llm_zero_shot
    F.S.sms = FakeSms()
    monkeypatch.setattr(F, "SMS_ROUTING", "confirm")
    calls = []
    monkeypatch.setattr(llm_zero_shot, "ask", lambda m, t: (calls.append(t) or {"label": "normal", "scam_type": ""}, 5, 0, 0))
    # MuRIL says scam -> the LLM is asked, and its 'normal' overrides (a false alarm avoided)
    r = client.post("/sms", json={"text": "Your KYC update is complete, thank you"}).json()
    assert r["routing"] == "confirm" and r["decided_by"] == "llm" and r["final"]["label"] == "normal" and len(calls) == 1
    # MuRIL says normal -> no LLM call at all
    r = client.post("/sms", json={"text": "See you at 6 near the station"}).json()
    assert r["decided_by"] == "muril" and len(calls) == 1


def test_sms_llm_budget_out_keeps_muril_answer(client, monkeypatch):
    F.S.sms = FakeSms()
    monkeypatch.setattr(F, "SMS_ROUTING", "confirm")
    monkeypatch.setitem(F.S.used, "sms_llm", 10**6)
    r = client.post("/sms", json={"text": "Update KYC now or account blocked"}).json()
    assert r["final"]["label"] == "scam" and r["decided_by"] == "muril" and "budget" in r["note"]
