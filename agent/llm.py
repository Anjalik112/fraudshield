"""Small LLM client for the investigator: Groq's OpenAI-compatible API, with usage tracking.

Set GROQ_API_KEY in .env. LLM_MODEL picks the model (default openai/gpt-oss-120b).
For tests, LLM_BACKEND=fake replays scripted answers instead of calling the API.
"""
import json
import os
import time
from pathlib import Path

import requests

PRICES = {"openai/gpt-oss-120b": (0.33, 0.71), "openai/gpt-oss-20b": (0.17, 0.36)}  # USD per 1M tokens in/out
URL = "https://api.groq.com/openai/v1/chat/completions"


def _load_env():
    for p in (Path(".env"), Path(__file__).resolve().parents[1] / ".env"):
        if p.exists():
            for line in p.read_text().splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"'))


_load_env()


class DailyLimit(RuntimeError):
    pass


class Usage:
    def __init__(self):
        self.calls, self.tokens_in, self.tokens_out, self.seconds = 0, 0, 0, 0.0

    def add(self, model, usage, seconds):
        self.calls += 1
        self.tokens_in += usage.get("prompt_tokens", 0)
        self.tokens_out += usage.get("completion_tokens", 0)
        self.seconds += seconds
        pin, pout = PRICES.get(model, PRICES["openai/gpt-oss-120b"])
        self.cost = (self.tokens_in * pin + self.tokens_out * pout) / 1e6

    def as_dict(self):
        return {"llm_calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "llm_seconds": round(self.seconds, 1), "usd": round(getattr(self, "cost", 0.0), 5)}


class LLM:
    def __init__(self, model=None, script=None):
        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.usage = Usage()
        self.script = list(script) if script is not None else None  # fake backend for tests
        if self.script is None and os.getenv("LLM_BACKEND") == "fake":
            self.script = []

    def chat(self, messages, tools=None, json_mode=False, max_tokens=4000):
        """One chat completion. Returns the assistant message dict (content and/or tool_calls)."""
        if self.script is not None:
            # scripted answers; when they run out, a fixed "monitor" report (enough for a dry run)
            msg = self.script.pop(0) if self.script else {"role": "assistant", "content": json.dumps(
                {"decision": "monitor", "risk": "low", "typology": "none", "summary": "dry run",
                 "evidence": [{"claim": "dry run", "txn_ids": [], "accounts": []}]})}
            self.usage.add(self.model, {"prompt_tokens": 0, "completion_tokens": 0}, 0)
            return msg
        body = {"model": self.model, "messages": messages, "temperature": 0.2, "max_completion_tokens": max_tokens}
        if tools:
            body["tools"] = tools
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(8):
            t = time.time()
            r = requests.post(URL, json=body, timeout=120,
                              headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY'].strip()}"})
            if r.status_code in (413, 429) or r.status_code >= 500:
                # 429 / 413 "tokens per minute": the free tier allows ~8k tokens a minute, so wait it out
                if r.status_code == 413 and "per minute" not in r.text:
                    raise RuntimeError(f"request too large for Groq: {r.text[:300]}")
                wait = float(r.headers.get("retry-after") or _wait_hint(r.text) or 2 ** attempt * 3)
                if "per day" in r.text or wait > 180:
                    raise DailyLimit(f"Groq daily token limit reached; try again later or set LLM_MODEL. {r.text[:200]}")
                print(f"  (Groq rate limit, waiting {wait:.0f}s)", flush=True)
                time.sleep(wait + 0.5)
                continue
            if r.status_code == 400 and json_mode and "json_validate_failed" in r.text:
                # the model wrote almost-valid JSON; ask again without JSON mode and parse it ourselves
                body.pop("response_format", None)
                continue
            r.raise_for_status()
            j = r.json()
            self.usage.add(self.model, j.get("usage", {}), time.time() - t)
            m = j["choices"][0]["message"]
            return {k: m[k] for k in ("content", "tool_calls") if m.get(k)}
        raise RuntimeError(f"Groq failed after retries: {r.status_code} {r.text[:200]}")


def _wait_hint(text):
    """Groq says e.g. 'Please try again in 7.38s' or 'in 1m2.5s'."""
    import re
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    return (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else None


def parse_json(text):
    """JSON from a model answer, tolerating ```json fences or text around it."""
    text = (text or "").strip()
    if "```" in text:
        text = text.split("```")[1].removeprefix("json")
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])
