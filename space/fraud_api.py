"""FraudShield live API (Phase 5).

  GET  /health                 what is loaded
  POST /sms {"text": ...}      scam SMS check: MuRIL first, LLM only when the risk rule says so (Phase 2)
  GET  /cases                  the laundering cases offered in the demo (Phase 3 + 4)
  GET  /case/{case_id}         instant facts about a case (no LLM): transfers, base rate, typology,
                               a saved agent report if there is one, and the dataset's label
  POST /investigate {"case_id"} start a live agent investigation; returns a job id
  GET  /job/{job_id}           steps so far, then the report (poll every ~2 s)

Groq is used for the agent and for the risky SMS; a daily cap keeps the free tier from running out.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # the tools use paths relative to the project folder
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "sms")]
os.environ.setdefault("LLM_MODEL", "openai/gpt-oss-20b")  # agent model: cheaper, its own daily limit on Groq
os.environ.setdefault("MURIL_MODEL", "askulkarni/muril-scam-sms")  # the fine-tuned MuRIL on the Hub

from agent import view, investigate_case  # noqa: E402
from llm import LLM, DailyLimit  # noqa: E402
from tools import Investigator  # noqa: E402

DAILY_INVESTIGATIONS = int(os.getenv("DAILY_INVESTIGATIONS", "25"))
DAILY_SMS_LLM = int(os.getenv("DAILY_SMS_LLM", "200"))
MAX_SMS_CHARS = 600
ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "https://anjalik112.github.io,http://localhost:8000,http://127.0.0.1:8000").split(",") if o]
# same rule as sms/cascade_eval.py: a link or phone number in a message MuRIL calls normal/promo -> ask the LLM
RISKY = re.compile(r"https?://|www\.|bit\.ly|tinyurl|wa\.me|t\.me|\b[\w-]+\.(in|com|xyz|top|app|click|co)\b"
                   r"|\[NUMBER\]|\d{10}", re.I)

app = FastAPI(title="FraudShield API")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


class S:
    inv: Investigator | None = None
    sms = None
    sms_error: str | None = None
    day = date.today()
    used = {"investigations": 0, "sms_llm": 0}
    jobs: dict = {}
    cache: dict = {}   # case_id -> finished live result (a case is only investigated live once a day)
    showcase: dict = json.loads((ROOT / "showcase.json").read_text()) if (ROOT / "showcase.json").exists() else {}


def _new_day():
    if S.day != date.today():
        S.day, S.used, S.cache = date.today(), {"investigations": 0, "sms_llm": 0}, {}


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
            "groq_key": bool(os.getenv("GROQ_API_KEY")), "agent_model": os.environ["LLM_MODEL"],
            "used_today": S.used, "limits": {"investigations": DAILY_INVESTIGATIONS, "sms_llm": DAILY_SMS_LLM}}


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
    if muril["label"] != "scam" and out["risky"]:
        if not os.getenv("GROQ_API_KEY") or S.used["sms_llm"] >= DAILY_SMS_LLM:
            out["note"] = "The risk rule would ask the LLM here, but the daily LLM budget is used up."
        else:
            from llm_zero_shot import SCAM_TYPES, ask
            S.used["sms_llm"] += 1
            res, ms, _, _ = await run_in_threadpool(ask, "openai/gpt-oss-120b", text)
            label = str(res.get("label", "")).lower()
            out["llm"] = {**res, "ms": round(ms)}
            if label in ("scam", "promo", "normal"):
                st = str(res.get("scam_type", "")).lower()
                out["final"] = {"label": label, "confidence": None,
                                "scam_type": (st if st in SCAM_TYPES else "other") if label == "scam" else ""}
                out["decided_by"] = "llm"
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
    return {"cases": _case_list()}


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


def _run(job_id, cid):
    job = S.jobs[job_id]
    try:
        res = investigate_case(cid, inv=Recorder(S.inv, job["steps"]), llm=LLM())
        job.update(status="done", result={k: res[k] for k in ("report", "problems_left", "first_draft_problems",
                                                                "revisions", "awaiting_approval", "usage")})
        S.cache[cid] = job["result"]
    except DailyLimit:
        job.update(status="error", error="Groq's free daily limit is used up. Saved reports still work.")
    except Exception as e:
        job.update(status="error", error=f"{type(e).__name__}: {str(e)[:200]}")


@app.post("/investigate")
def investigate(body: InvestigateIn):
    _new_day()
    cid = body.case_id.upper()
    if "error" in S.inv.get_case(cid):
        raise HTTPException(404, f"no case {cid}")
    job_id = uuid.uuid4().hex[:12]
    if cid in S.cache:  # already investigated live today: replay instead of spending tokens again
        S.jobs[job_id] = {"case_id": cid, "status": "done", "steps": [], "result": S.cache[cid], "cached": True}
        return {"job_id": job_id, "cached": True}
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(503, "No GROQ_API_KEY secret on the server.")
    if S.used["investigations"] >= DAILY_INVESTIGATIONS:
        raise HTTPException(429, "Today's live investigations are used up (free Groq tier). Saved reports still work.")
    S.used["investigations"] += 1
    S.jobs[job_id] = {"case_id": cid, "status": "running", "steps": [], "result": None, "started": time.time()}
    threading.Thread(target=_run, args=(job_id, cid), daemon=True).start()
    return {"job_id": job_id, "cached": False}


@app.get("/job/{job_id}")
def job(job_id: str):
    j = S.jobs.get(job_id)
    if not j:
        raise HTTPException(404, "unknown job")
    return {**j, "elapsed": round(time.time() - j.get("started", time.time()), 1)}
