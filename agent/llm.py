"""Small LLM client for the investigator, with usage tracking. Four backends behind one .chat():

  groq     Groq's OpenAI-compatible API (free tier; used by the public demo).   needs GROQ_API_KEY
  bedrock  AWS Bedrock. gpt-oss models go through Bedrock's OpenAI-compatible endpoint,
           Claude models through the Converse API. Both use a Bedrock API key.   needs AWS_BEARER_TOKEN_BEDROCK
  local    any OpenAI-compatible server you run yourself, e.g. vLLM serving the distilled 3B model
           (training/, README Phase 6). No key, no cost.                          needs LOCAL_LLM_URL
  fake     scripted answers for tests (LLM_BACKEND=fake, or LLM(script=[...]))

Settings (.env or environment):
  LLM_PROVIDER    groq (default) | bedrock | local
  LLM_MODEL       e.g. openai/gpt-oss-120b (Groq), openai.gpt-oss-120b-1:0 or a Claude model ID (Bedrock)
  BEDROCK_REGION  default us-west-2
  LLM_PRICE       optional "in,out" USD per 1M tokens for a model not in PRICES (e.g. a Claude model)
  LOCAL_LLM_URL   default http://localhost:8000/v1 (vLLM's OpenAI-compatible server); LOCAL_LLM_KEY if it needs one
Keys are read from .env and never printed.
"""
import json
import os
import re
import time
from pathlib import Path

import requests

# USD per 1M tokens (input, output). Bedrock prices change: confirm them on
# https://aws.amazon.com/bedrock/pricing/ before quoting a cost. Token counts are saved per case,
# so a cost can always be recomputed later with corrected prices.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71), "openai/gpt-oss-20b": (0.17, 0.36),            # Groq (as before)
    "openai.gpt-oss-120b-1:0": (0.15, 0.60), "openai.gpt-oss-20b-1:0": (0.07, 0.30),   # Bedrock: check page
}
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = {"groq": "openai/gpt-oss-120b", "bedrock": "openai.gpt-oss-120b-1:0", "local": "fraudshield-3b"}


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


def price(model):
    if model in PRICES:
        return PRICES[model]
    env = os.getenv("LLM_PRICE")
    if env:
        a, b = env.split(",")
        return float(a), float(b)
    return (0.0, 0.0)                     # unknown price: tokens are still recorded


class Usage:
    def __init__(self):
        self.calls, self.tokens_in, self.tokens_out, self.seconds, self.cost = 0, 0, 0, 0.0, 0.0

    def add(self, model, usage, seconds):
        self.calls += 1
        self.tokens_in += usage.get("prompt_tokens", 0)
        self.tokens_out += usage.get("completion_tokens", 0)
        self.seconds += seconds
        pin, pout = price(model)
        self.cost = (self.tokens_in * pin + self.tokens_out * pout) / 1e6

    def as_dict(self):
        return {"llm_calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "llm_seconds": round(self.seconds, 1), "usd": round(self.cost, 5)}


class LLM:
    def __init__(self, model=None, script=None, provider=None):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL.get(self.provider, DEFAULT_MODEL["groq"])
        if self.provider == "bedrock" and self.model.startswith("openai/"):
            # Groq's name -> Bedrock's name for the same model: openai/gpt-oss-20b -> openai.gpt-oss-20b-1:0
            self.model = "openai." + self.model.split("/", 1)[1] + "-1:0"
        self.region = os.getenv("BEDROCK_REGION", "us-west-2")
        self.usage = Usage()
        self.script = list(script) if script is not None else None  # fake backend for tests
        if self.script is None and os.getenv("LLM_BACKEND") == "fake":
            self.script = []

    @property
    def name(self):
        """Short label for file names and tables, e.g. 'bedrock-gpt-oss-120b'."""
        m = self.model.split("/")[-1]
        for p in ("us.", "global.", "apac.", "eu.", "anthropic.", "openai."):
            m = m.removeprefix(p)
        m = re.sub(r"(-v\d+)?(-\d+)?:\d+$", "", m)
        return f"{self.provider}-{m}"

    def chat(self, messages, tools=None, json_mode=False, max_tokens=4000):
        """One chat completion. Returns the assistant message dict (content and/or tool_calls)."""
        if self.script is not None:
            # scripted answers; when they run out, a fixed "monitor" report (enough for a dry run)
            msg = self.script.pop(0) if self.script else {"role": "assistant", "content": json.dumps(
                {"decision": "monitor", "risk": "low", "typology": "none", "summary": "dry run",
                 "evidence": [{"claim": "dry run", "txn_ids": [], "accounts": []}]})}
            self.usage.add(self.model, {"prompt_tokens": 0, "completion_tokens": 0}, 0)
            return msg
        if self.provider == "bedrock" and "anthropic" in self.model:
            return self._converse(messages, tools, json_mode, max_tokens)
        return self._openai_compatible(messages, tools, json_mode, max_tokens)

    # ------------------------------------------------------------------ OpenAI-style (Groq, Bedrock gpt-oss)
    def _openai_compatible(self, messages, tools, json_mode, max_tokens):
        if self.provider == "bedrock":
            url = f"https://bedrock-runtime.{self.region}.amazonaws.com/openai/v1/chat/completions"
            key, who = os.environ["AWS_BEARER_TOKEN_BEDROCK"].strip(), "Bedrock"
            body = {"model": self.model, "messages": messages, "temperature": 0.2, "max_tokens": max_tokens}
        elif self.provider == "local":
            # a self-hosted model: greedy, as in the Kaggle evaluation (training/serve_vllm.ipynb)
            url = os.getenv("LOCAL_LLM_URL", "http://localhost:8000/v1").rstrip("/") + "/chat/completions"
            key, who = os.getenv("LOCAL_LLM_KEY", "none").strip(), "local model"
            body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        else:
            url, key, who = GROQ_URL, os.environ["GROQ_API_KEY"].strip(), "Groq"
            body = {"model": self.model, "messages": messages, "temperature": 0.2, "max_completion_tokens": max_tokens}
        if tools:
            body["tools"] = tools
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = None
        for attempt in range(8):
            t = time.time()
            r = requests.post(url, json=body, timeout=180, headers={"Authorization": f"Bearer {key}"})
            if r.status_code in (413, 429) or r.status_code >= 500:
                # Groq free tier: ~8k tokens a minute, so wait it out. Bedrock: throttling.
                if r.status_code == 413 and "per minute" not in r.text:
                    raise RuntimeError(f"request too large for {who}: {r.text[:300]}")
                wait = float(r.headers.get("retry-after") or _wait_hint(r.text) or 2 ** attempt * 3)
                if "per day" in r.text or wait > 180:
                    raise DailyLimit(f"{who} daily token limit reached; try again later. {r.text[:200]}")
                print(f"  ({who} rate limit, waiting {wait:.0f}s)", flush=True)
                time.sleep(wait + 0.5)
                continue
            if r.status_code == 400 and "response_format" in body and (
                    "json_validate_failed" in r.text or "response_format" in r.text):
                # almost-valid JSON, or JSON mode not supported here: ask without it and parse ourselves
                body.pop("response_format")
                continue
            if r.status_code in (401, 403):
                raise RuntimeError(f"{who} refused the key or model access ({r.status_code}): {r.text[:300]}")
            if r.status_code >= 400:
                raise RuntimeError(f"{who} error {r.status_code} for model {self.model}: {r.text[:400]}")
            j = r.json()
            self.usage.add(self.model, j.get("usage", {}), time.time() - t)
            m = j["choices"][0]["message"]
            out = {k: m[k] for k in ("content", "tool_calls") if m.get(k)}
            if out.get("content"):
                out["content"] = _strip_reasoning(out["content"])
            return out
        raise RuntimeError(f"{who} failed after retries: {r.status_code} {r.text[:200]}")

    # ------------------------------------------------------------------ Bedrock Converse (Claude)
    def _converse(self, messages, tools, json_mode, max_tokens):
        url = (f"https://bedrock-runtime.{self.region}.amazonaws.com/model/"
               f"{requests.utils.quote(self.model, safe='')}/converse")
        key = os.environ["AWS_BEARER_TOKEN_BEDROCK"].strip()
        system, conv = _to_converse(messages)
        if json_mode:
            system.append({"text": "Answer with one JSON object only, no other text."})
        body = {"messages": conv, "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.2}}
        if system:
            body["system"] = system
        if tools:
            body["toolConfig"] = {"tools": [{"toolSpec": {
                "name": t["function"]["name"], "description": t["function"].get("description", ""),
                "inputSchema": {"json": t["function"].get("parameters", {"type": "object", "properties": {}})}}}
                for t in tools]}
        r = None
        for attempt in range(8):
            t = time.time()
            r = requests.post(url, json=body, timeout=180, headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 429 or r.status_code >= 500:
                wait = min(2 ** attempt * 3, 120)
                print(f"  (Bedrock throttled, waiting {wait}s)", flush=True)
                time.sleep(wait)
                continue
            if r.status_code in (401, 403):
                raise RuntimeError(f"Bedrock refused the key or model access ({r.status_code}): {r.text[:300]}")
            if r.status_code >= 400:
                raise RuntimeError(f"Bedrock error {r.status_code} for model {self.model}: {r.text[:400]}")
            j = r.json()
            u = j.get("usage", {})
            self.usage.add(self.model, {"prompt_tokens": u.get("inputTokens", 0),
                                        "completion_tokens": u.get("outputTokens", 0)}, time.time() - t)
            text, calls = [], []
            for c in j["output"]["message"]["content"]:
                if "text" in c:
                    text.append(c["text"])
                elif "toolUse" in c:
                    tu = c["toolUse"]
                    calls.append({"id": tu["toolUseId"], "type": "function",
                                  "function": {"name": tu["name"], "arguments": json.dumps(tu.get("input", {}))}})
            out = {}
            if text:
                out["content"] = "\n".join(text)
            if calls:
                out["tool_calls"] = calls
            return out
        raise RuntimeError(f"Bedrock failed after retries: {r.status_code} {r.text[:200]}")


def _to_converse(messages):
    """OpenAI-style messages -> (system blocks, Converse messages). Converse needs alternating
    user/assistant turns, and tool results go back as toolResult blocks inside a user turn."""
    system, conv = [], []

    def push(role, block):
        if conv and conv[-1]["role"] == role:
            conv[-1]["content"].append(block)
        else:
            conv.append({"role": role, "content": [block]})

    for m in messages:
        role = m["role"]
        if role in ("system", "developer"):
            system.append({"text": m["content"]})
        elif role == "tool":
            push("user", {"toolResult": {"toolUseId": m["tool_call_id"],
                                         "content": [{"text": m["content"] or "(empty)"}]}})
        elif role == "assistant":
            if m.get("content"):
                push("assistant", {"text": m["content"]})
            for c in m.get("tool_calls") or []:
                args = c["function"].get("arguments") or "{}"
                push("assistant", {"toolUse": {"toolUseId": c["id"], "name": c["function"]["name"],
                                               "input": json.loads(args) if isinstance(args, str) else args}})
        else:
            push("user", {"text": m.get("content") or "(empty)"})
    if conv and conv[0]["role"] != "user":
        conv.insert(0, {"role": "user", "content": [{"text": "Begin."}]})
    return system, conv


def _strip_reasoning(text):
    """Bedrock's gpt-oss can put its reasoning in <reasoning>...</reasoning> before the answer."""
    return re.sub(r"<reasoning>.*?</reasoning>", "", text, flags=re.DOTALL).strip()


def _wait_hint(text):
    """Groq says e.g. 'Please try again in 7.38s' or 'in 1m2.5s'."""
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    return (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else None


def parse_json(text):
    """The first JSON object in a model answer, tolerating ```json fences, text around it, and a stray extra "{"
    before it (Bedrock's gpt-oss in JSON mode sometimes answers '{\n{ "case_id": ... }')."""
    text = (text or "").strip()
    if "```" in text:
        text = text.split("```")[1].removeprefix("json")
    decoder = json.JSONDecoder()
    first_error = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except ValueError as e:
            first_error = first_error or e
            continue
        if isinstance(obj, dict):
            return obj
    raise first_error or ValueError("no JSON object in the answer")


if __name__ == "__main__":
    # quick connection check:  python agent/llm.py
    llm = LLM()
    print(f"provider={llm.provider} model={llm.model}")
    print(llm.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=300))
    print(llm.usage.as_dict())
