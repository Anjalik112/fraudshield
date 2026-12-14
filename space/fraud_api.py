"""FraudShield live API (Phase 5).

  GET  /health                 what is loaded
  POST /sms {"text": ...}      scam SMS check. SMS_ROUTING=confirm (default, for MuRIL v2): MuRIL decides, and a
                               "scam" verdict is confirmed by the LLM before it is shown. SMS_ROUTING=risk (v1):
                               the LLM checks safe-looking messages that contain a link or number.
                               On 418 real SMS: v2 + confirm = macro-F1 0.772, 94% of scams caught.
  GET  /cases                  the laundering cases offered in the demo (Phase 3 + 4)
  GET  /case/{case_id}         instant facts about a case (no LLM): transfers, base rate, typology,
                               the decision model's held-out probability, a saved agent report, the label
  POST /investigate {"case_id"} start a live agent investigation; returns a job id
  GET  /job/{job_id}           steps so far, then the report (poll every ~2 s)
  GET  /metrics                Prometheus metrics: requests, latency, LLM runs by provider, fallbacks, quota
Every request is logged as one JSON line (request id, route, status, ms); the id is echoed in X-Request-ID.

LLM routing for the agent (every result says which one answered, in "answered_by"):
  1. today's cache: a case investigated live today is replayed, not re-run
  2. Groq gpt-oss-20b, then Groq gpt-oss-120b (separate free daily limits)
  3. if both are used up: no error; the visitor gets the saved real report for the case (if any)
     and the no-LLM facts, labelled as saved
Interview mode: POST /investigate {"case_id", "interview_code"}. When the code matches the
INTERVIEW_CODE secret, that one run goes to AWS Bedrock (gpt-oss-120b), with its own small daily cap.
Without the code Bedrock is never called, so public traffic cannot spend AWS credits.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # the tools use paths relative to the project folder
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "sms")]
os.environ.setdefault("LLM_MODEL", "openai/gpt-oss-20b")  # agent model: cheaper, its own daily limit on Groq
os.environ.setdefault("MURIL_MODEL", "askulkarni/muril-scam-sms")  # the fine-tuned MuRIL on the Hub (set to the v2 repo)
SMS_ROUTING = os.getenv("SMS_ROUTING", "confirm" if "v2" in os.environ["MURIL_MODEL"] else "risk")

from agent import view, investigate_case  # noqa: E402
from llm import LLM, DailyLimit  # noqa: E402
from tools import Investigator  # noqa: E402

DAILY_INVESTIGATIONS = int(os.getenv("DAILY_INVESTIGATIONS", "25"))
DAILY_SMS_LLM = int(os.getenv("DAILY_SMS_LLM", "200"))
DAILY_BEDROCK = int(os.getenv("DAILY_BEDROCK", "10"))           # interview-mode runs per day, at most
BEDROCK_MODEL = os.getenv("BEDROCK_MODEL", "openai.gpt-oss-120b-1:0")
GROQ_CHAIN = [m.strip() for m in os.getenv("GROQ_CHAIN", "openai/gpt-oss-20b,openai/gpt-oss-120b").split(",") if m]
MAX_SMS_CHARS = 600
ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "https://anjalik112.github.io,http://localhost:8000,http://127.0.0.1:8000").split(",") if o]
# same rule as sms/cascade_eval.py: a link or phone number in a message MuRIL calls normal/promo -> ask the LLM
RISKY = re.compile(r"https?://|www\.|bit\.ly|tinyurl|wa\.me|t\.me|\b[\w-]+\.(in|com|xyz|top|app|click|co)\b"
                   r"|\[NUMBER\]|\d{10}", re.I)

app = FastAPI(title="FraudShield API")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"],
                   expose_headers=["X-Request-ID"])

# ------------------------------------------------------------------ observability
log = logging.getLogger("fraudshield")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False


def jlog(event, **fields):
    """One JSON object per line: easy to grep, and ready for any log collector."""
    log.info(json.dumps({"ts": round(time.time(), 3), "event": event, **fields}, default=str))


M_REQ = Counter("fraudshield_http_requests_total", "HTTP requests", ["route", "method", "status"])
M_LAT = Histogram("fraudshield_http_request_seconds", "HTTP request latency", ["route"],
                  buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
M_LLM = Counter("fraudshield_agent_runs_total", "Agent investigations by who answered and how it ended",
                ["provider", "model", "outcome"])
M_FALLBACK = Counter("fraudshield_fallbacks_total", "Times a cheaper or saved path was used", ["kind"])
M_SMS = Counter("fraudshield_sms_total", "SMS checks by who decided", ["decided_by", "label"])
M_USED = Gauge("fraudshield_quota_used_today", "Daily quota used", ["kind"])
M_LIMIT = Gauge("fraudshield_quota_limit", "Daily quota limit", ["kind"])


@app.middleware("http")
async def observe(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")   # /case/{case_id}, not /case/C003
        dt = time.perf_counter() - t0
        if route != "/metrics":
            M_REQ.labels(route, request.method, str(status)).inc()
            M_LAT.labels(route).observe(dt)
            jlog("request", request_id=rid, method=request.method, route=route, status=status, ms=round(dt * 1000, 1))


@app.get("/metrics")
def metrics():
    _new_day()
    for k, v in S.used.items():
        if k != "wrong_codes":
            M_USED.labels(k).set(v)
    for k, v in {"investigations": DAILY_INVESTIGATIONS, "sms_llm": DAILY_SMS_LLM, "bedrock": DAILY_BEDROCK}.items():
        M_LIMIT.labels(k).set(v)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class S:
    inv: Investigator | None = None
    sms = None
    sms_error: str | None = None
    day = date.today()
    used = {"investigations": 0, "sms_llm": 0, "bedrock": 0, "wrong_codes": 0}
    groq_exhausted: set = set()   # Groq models that hit their daily limit today
    jobs: dict = {}
    case_list: list | None = None
    cache: dict = {}   # case_id -> finished live result (a case is only investigated live once a day)
    showcase: dict = json.loads((ROOT / "showcase.json").read_text()) if (ROOT / "showcase.json").exists() else {}
    decisions: dict = {}   # case_id -> out-of-fold probability from agent/decision_model.py


def _load_decisions():
    """Each case's probability from the cross-validation run in which that case was held out,
    so the demo never shows a model judging a case it was trained on."""
    import csv
    for f in (ROOT / "data" / "decision_model_cases.csv", ROOT.parent / "reports" / "decision_model_cases.csv"):
        if f.exists():
            with f.open() as fh:
                S.decisions = {r["case_id"]: (float(r["model_p"]), r["model"] == "1") for r in csv.DictReader(fh)}
            return


def _new_day():
    if S.day != date.today():
        S.day, S.cache = date.today(), {}
        S.used = {"investigations": 0, "sms_llm": 0, "bedrock": 0, "wrong_codes": 0}
        S.groq_exhausted = set()


def _locked(inv):
    """One DuckDB connection is shared by request threads and agent threads: serialise tool calls."""
    lock = threading.Lock()
    for name in ("get_case", "alert_statistics", "account_history", "explain_transfer", "expand_network",
                 "match_typology"):
        f = getattr(inv, name)

        def safe(*a, _f=f, **k):
            with lock:
                return _f(*a, **k)
        setattr(inv, name, safe)
    inv.lock = lock
    return inv


@app.on_event("startup")
def load():
    S.inv = _locked(Investigator())
    _load_decisions()
    threading.Thread(target=_load_sms, daemon=True).start()  # MuRIL takes ~30 s to download the first time


def _load_sms():
    try:
        from detector import ScamDetector
        S.sms = ScamDetector(use_llm=False)
    except Exception as e:  # the rest of the API keeps working
        S.sms_error = f"{type(e).__name__}: {e}"


@app.get("/health")
def health():
    _new_day()
    return {"cases_db": S.inv is not None, "sms_model": S.sms is not None, "sms_error": S.sms_error,
            "groq_key": bool(os.getenv("GROQ_API_KEY")), "agent_models": GROQ_CHAIN,
            "groq_models_used_up_today": sorted(S.groq_exhausted),
            "interview_mode_ready": _interview_ready(), "used_today": {k: v for k, v in S.used.items() if k != "wrong_codes"},
            "limits": {"investigations": DAILY_INVESTIGATIONS, "sms_llm": DAILY_SMS_LLM, "bedrock": DAILY_BEDROCK}}


def _interview_ready():
    return bool(os.getenv("INTERVIEW_CODE") and os.getenv("AWS_BEARER_TOKEN_BEDROCK"))


# ------------------------------------------------------------------ Phase 2: SMS
class SmsIn(BaseModel):
    text: str = Field(min_length=3, max_length=MAX_SMS_CHARS)


@app.post("/sms")
async def sms(body: SmsIn):
    if S.sms is None:
        raise HTTPException(503, "The SMS model is still loading (about 30 s after the Space wakes up). "
                                 + (S.sms_error or "Try again shortly."))
    _new_day()
    text = body.text.strip()
    t0 = time.perf_counter()
    probs = await run_in_threadpool(S.sms.probabilities, [text])
    muril = S.sms.from_muril(probs[0])
    top = sorted(zip(S.sms.classes, map(float, probs[0])), key=lambda x: -x[1])[:4]
    out = {"muril": {**muril, "ms": round((time.perf_counter() - t0) * 1000, 1),
                     "top_classes": [{"class": c, "p": round(p, 4)} for c, p in top]},
           "risky": bool(RISKY.search(text)), "final": dict(muril), "decided_by": "muril", "llm": None}
    ask_llm = (muril["label"] == "scam") if SMS_ROUTING == "confirm" else (muril["label"] != "scam" and out["risky"])
    out["routing"] = SMS_ROUTING
    if ask_llm:
        if not os.getenv("GROQ_API_KEY") or S.used["sms_llm"] >= DAILY_SMS_LLM:
            out["note"] = "The LLM check would run here, but today's LLM budget is used up, so MuRIL's answer stands."
            M_FALLBACK.labels("sms_llm_budget").inc()
        else:
            from llm_zero_shot import SCAM_TYPES, ask
            S.used["sms_llm"] += 1
            try:
                res, ms, _, _ = await run_in_threadpool(ask, "openai/gpt-oss-120b", text)
            except Exception:   # Groq limit or outage: MuRIL's answer stands, never an error page
                res, ms = None, 0
                out["note"] = "The LLM check is unavailable right now, so MuRIL's answer stands."
                M_FALLBACK.labels("sms_llm_error").inc()
            label = str((res or {}).get("label", "")).lower()
            out["llm"] = {**res, "ms": round(ms)} if res else None
            if label in ("scam", "promo", "normal"):
                st = str(res.get("scam_type", "")).lower()
                out["final"] = {"label": label, "confidence": None,
                                "scam_type": (st if st in SCAM_TYPES else "other") if label == "scam" else ""}
                out["decided_by"] = "llm"
    M_SMS.labels(out["decided_by"], out["final"]["label"]).inc()
    return out


# ------------------------------------------------------------------ Phase 3 + 4: cases and the agent
def _case_list():
    ids = list(S.showcase) + ["C001", "C003", "C010", "C020"]
    seen, out = set(), []
    for cid in ids:
        if cid in seen:
            continue
        seen.add(cid)
        c, st = S.inv.get_case(cid), S.inv.alert_statistics(cid)
        if "error" in c:
            continue
        out.append({"case_id": cid, "n_transfers": c["n_transfers"], "n_accounts": c["n_accounts"],
                    "hit_rate": st["hit_rate"], "has_saved_report": cid in S.showcase})
    return out


@app.get("/cases")
def cases():
    # the list never changes while the server runs: build it once (a load test showed p50 130 ms -> ~3 ms)
    if S.case_list is None:
        S.case_list = _case_list()
    return {"cases": S.case_list}


def _truth(case_id):
    with S.inv.lock:
        lab = S.inv.con.execute("""select count(*), sum(label), string_agg(distinct pattern, ', ')
                                   from cases join ground_truth using (txn_id) where case_id = ?""",
                                [case_id]).fetchone()
    n, k, pats = lab
    return {"laundering": bool(k * 2 >= n), "laundering_transfers": int(k or 0), "transfers": int(n),
            "patterns": [p for p in (pats or "").split(", ") if p]}


@app.get("/case/{case_id}")
def case(case_id: str):
    c = S.inv.get_case(case_id.upper())
    if "error" in c:
        raise HTTPException(404, c["error"])
    cid = c["case_id"]
    st = S.inv.alert_statistics(cid)
    return {"case": c, "alert_statistics": st, "typology": S.inv.match_typology(cid),
            "rule_decision": "file_SAR" if st["hit_rate"] >= 0.5 else "close",
            "decision_model": ({"p_laundering": S.decisions[cid][0], "decision": "file_SAR" if S.decisions[cid][1] else "close",
                                "note": "calibrated gradient boosting on the tools' findings; this case was held out in training"}
                               if cid in S.decisions else None),
            "saved_report": S.showcase.get(cid), "truth": _truth(cid)}


class Recorder:
    """Wraps the tools so the page can show each step while the agent is still working."""
    def __init__(self, inv, steps):
        self._inv, self._steps = inv, steps

    def __getattr__(self, name):
        f = getattr(self._inv, name)
        if not callable(f) or name.startswith("_") or name in ("con", "lock"):
            return f

        def call(*a, **k):
            r = f(*a, **k)
            self._steps.append({"tool": name, "args": k or list(a), "result": view(r, 700), "t": round(time.time(), 1)})
            return r
        return call


class InvestigateIn(BaseModel):
    case_id: str = Field(pattern=r"^[Cc]\d{3}$")
    interview_code: str | None = Field(default=None, max_length=64)


RESULT_KEYS = ("report", "problems_left", "first_draft_problems", "revisions", "awaiting_approval", "usage")


def _saved(cid, reason):
    """No live LLM available: hand back the saved real report (if any), clearly labelled. Never an error page."""
    saved = S.showcase.get(cid)
    msg = (f"{reason} Showing the agent's saved report for {cid} from an earlier live run."
           if saved else f"{reason} There is no saved report for {cid}; its facts, base rate and money-flow "
                         "pattern above need no LLM. Try a case marked 'saved report', or come back tomorrow.")
    return {"status": "done", "steps": [], "note": msg,
            "result": {"report": saved["report"], "tools": saved.get("tools")} if saved else None,
            "answered_by": {"provider": "saved", "model": (saved or {}).get("model")}}


def _run(job_id, cid, chain):
    """Try each (provider, model) in order; a daily limit moves on to the next one."""
    job = S.jobs[job_id]
    for provider, model in chain:
        job["steps"].clear()
        try:
            res = investigate_case(cid, inv=Recorder(S.inv, job["steps"]), llm=LLM(provider=provider, model=model))
            job.update(status="done", result={k: res[k] for k in RESULT_KEYS},
                       answered_by={"provider": provider, "model": model})
            if provider == "groq":
                S.cache[cid] = {"result": job["result"], "answered_by": job["answered_by"]}
            M_LLM.labels(provider, model, "done").inc()
            jlog("investigation", case_id=cid, provider=provider, model=model, outcome="done",
                 seconds=round(time.time() - job["started"], 1), **res.get("usage", {}))
            return
        except DailyLimit:
            M_LLM.labels(provider, model, "daily_limit").inc()
            M_FALLBACK.labels("next_model").inc()
            if provider == "groq":
                S.groq_exhausted.add(model)
            continue
        except Exception as e:
            M_LLM.labels(provider, model, "error").inc()
            jlog("investigation", case_id=cid, provider=provider, model=model, outcome="error", error=str(e)[:200])
            job.update(status="error", error=f"{type(e).__name__}: {str(e)[:200]}",
                       answered_by={"provider": provider, "model": model})
            return
    M_FALLBACK.labels("saved_report").inc()
    job.update(**_saved(cid, "Today's free live-AI quota is used up."))


@app.post("/investigate")
def investigate(body: InvestigateIn):
    _new_day()
    cid = body.case_id.upper()
    if "error" in S.inv.get_case(cid):
        raise HTTPException(404, f"no case {cid}")
    job_id = uuid.uuid4().hex[:12]

    if body.interview_code:   # interview mode: this run, and only this run, goes to AWS Bedrock
        if S.used["wrong_codes"] >= 20 or not _interview_ready() or not hmac.compare_digest(
                body.interview_code.strip().encode(), os.environ["INTERVIEW_CODE"].encode()):
            S.used["wrong_codes"] += 1
            raise HTTPException(403, "Interview mode is not available.")
        if S.used["bedrock"] >= DAILY_BEDROCK:
            raise HTTPException(429, "Interview mode has reached today's cap.")
        S.used["bedrock"] += 1
        chain = [("bedrock", BEDROCK_MODEL)]
    else:
        if cid in S.cache:  # already investigated live today: replay instead of spending tokens again
            M_FALLBACK.labels("todays_cache").inc()
            S.jobs[job_id] = {"case_id": cid, "status": "done", "steps": [], "cached": True, **S.cache[cid]}
            return {"job_id": job_id, "cached": True}
        chain = [("groq", m) for m in GROQ_CHAIN if m not in S.groq_exhausted]
        if not os.getenv("GROQ_API_KEY") or not chain or S.used["investigations"] >= DAILY_INVESTIGATIONS:
            M_FALLBACK.labels("saved_report").inc()
            S.jobs[job_id] = {"case_id": cid, "cached": False, **_saved(cid, "Today's free live-AI quota is used up.")}
            return {"job_id": job_id, "cached": False, "saved": True}
        S.used["investigations"] += 1

    S.jobs[job_id] = {"case_id": cid, "status": "running", "steps": [], "result": None, "started": time.time(),
                      "answered_by": {"provider": chain[0][0], "model": chain[0][1]}}
    threading.Thread(target=_run, args=(job_id, cid, chain), daemon=True).start()
    return {"job_id": job_id, "cached": False, "provider": chain[0][0]}


@app.get("/job/{job_id}")
def job(job_id: str):
    j = S.jobs.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    return {**j, "elapsed": round(time.time() - j.get("started", time.time()), 1)}
