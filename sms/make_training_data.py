"""Phase 2, Step 2: build the training data for the scam SMS detector.

Run (from C:\\personal\\fraudshield):   python sms\\make_training_data.py
Needs GROQ_API_KEY in a .env file in the project folder (never commit .env).
Writes sms/train_sms.csv. Safe to stop and re-run: finished batches are kept in
sms/generated_raw.jsonl and are not requested again.

Sources:
1. UCI SMS Spam Collection: real English messages. Only the "ham" (normal) ones are used;
   its "spam" mixes UK premium-rate scams with adverts, so its labels don't fit ours.
2. Messages generated with an LLM on Groq, for every scam type in English, Hinglish and
   Hindi, plus promos, normal messages and HARD NEGATIVES: genuine messages that look
   like scams (a bank's real fraud warning, a real KYC reminder without a link). Without
   hard negatives the model just learns "mentions KYC = scam".

Checks:
- Duplicates and near-duplicates are removed.
- Anything too similar to a message in sms/test_sms.csv is removed, so the model can't
  score well by having memorised the test set (the same kind of leakage as in Phase 1).
"""
import csv
import io
import json
import os
import re
import time
import urllib.request
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "generated_raw.jsonl"
OUT = HERE / "train_sms.csv"
TEST = HERE / "test_sms.csv"

MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
PER_BATCH = 20
UCI_URL = os.getenv("UCI_URL", "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip")
UCI_NORMAL_SAMPLE = 1500

SCAM_TYPES = {
    "kyc": "KYC / PAN / Aadhaar update or expiry, account will be blocked, click a link",
    "prize": "lottery, lucky draw, contest or prize win, pay a fee or share details to claim",
    "job": "work-from-home or part-time job, earn money daily, liking videos or tasks, registration fee",
    "loan": "instant or pre-approved loan with no documents, pay a processing fee first",
    "delivery": "parcel held or address incomplete, customs or redelivery fee, tracking link",
    "bill": "electricity, gas or water connection will be cut tonight, call an officer",
    "investment": "guaranteed returns, stock tips group, crypto doubling, trading app",
    "account_block": "bank account, UPI or card blocked or suspended, share OTP or verify via link",
    "other": "impersonation: police or cyber-crime 'digital arrest', a relative's friend needing money urgently, FASTag, refund scams",
}
NORMAL_KINDS = {
    "otp": "one-time passwords from banks, apps and websites",
    "bank_alert": "account debited or credited alerts, balance updates, card transactions",
    "delivery": "genuine order shipped, out for delivery and delivered updates",
    "personal": "messages between family, friends and colleagues",
    "service": "appointments, bookings, flight or train status, bill generated with a due date",
}
HARD_NEGATIVES = (
    "GENUINE messages that use scam-like words but are not scams: a bank's real warning "
    "'never share your OTP', a real KYC reminder asking you to visit the branch (no link, "
    "no threat), a real loan offer from a known bank in the official app, a real electricity "
    "bill reminder with the official payment app, a real 'transaction declined' alert"
)
LANGS = {
    "english": "English, the way Indian SMS are written",
    "hinglish": "Hinglish: Hindi written in Roman letters, mixed with English words",
    "hindi": "Hindi in Devanagari script (numbers and links can stay in English)",
}


def jobs():
    """(key, label, scam_type, language, description, count) for every batch to generate."""
    out = []
    for lang in LANGS:
        n = 1 if lang == "hindi" else 2  # fewer Hindi batches: Devanagari SMS are rarer
        for st, desc in SCAM_TYPES.items():
            for b in range(n):
                out.append((f"scam-{st}-{lang}-{b}", "scam", st, lang, f"SCAM messages: {desc}", PER_BATCH))
        for b in range(n + 1):
            out.append((f"promo-{lang}-{b}", "promo", "", lang,
                        "PROMOTIONAL messages from shops, telecoms, apps and restaurants: offers, "
                        "discounts, sales. Annoying but genuine, not fraud", PER_BATCH))
        for kind, desc in NORMAL_KINDS.items():
            out.append((f"normal-{kind}-{lang}", "normal", "", lang, f"NORMAL messages: {desc}", PER_BATCH))
        for b in range(n):
            out.append((f"hardneg-{lang}-{b}", "normal", "", lang, HARD_NEGATIVES, PER_BATCH))
    return out


PROMPT = """You are creating training data for a classifier that PROTECTS people in India from SMS scams.
Write {n} different SMS messages.
Type: {desc}
Language: {lang}
Rules:
- Vary length, tone, sender style, amounts, typos and formatting like real Indian SMS.
- Use made-up names, numbers and links. Never use a real company's real website.
- Write [NUMBER] for phone numbers and [OTP] for OTP digits.
Return JSON only: {{"messages": ["...", "..."]}}"""


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def groq(prompt):
    key = os.environ["GROQ_API_KEY"]
    base = os.getenv("GROQ_BASEURL", "https://api.groq.com/openai/v1")
    for model in MODELS:
        for attempt in range(4):
            r = requests.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "temperature": 1.0, "reasoning_effort": "low",
                      "response_format": {"type": "json_object"},
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=120,
            )
            if r.status_code == 429:  # free-tier rate limit: wait and retry
                wait = float(r.headers.get("retry-after", 20))
                print(f"   rate limited, waiting {wait:.0f}s")
                time.sleep(wait)
                continue
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"]["content"]
            else:
                err = r.json().get("error", {}) if r.headers.get("content-type", "").startswith("application/json") else {}
                text = err.get("failed_generation") if err.get("code") == "json_validate_failed" else None
                if text is None:
                    print(f"   {model}: HTTP {r.status_code} {str(err.get('message', r.text))[:120]}")
                    break  # try the next model
            m = re.search(r"\{.*\}", text or "", re.S)
            try:
                msgs = json.loads(m.group(0))["messages"] if m else []
                return [s.strip() for s in msgs if isinstance(s, str) and len(s.strip()) > 10], model
            except (ValueError, KeyError, TypeError):
                continue
    return [], None


def normalise(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def too_similar(a, b, limit=0.85):
    return SequenceMatcher(None, a, b).ratio() >= limit


def main():
    load_env()
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("Put GROQ_API_KEY=your_key in a .env file in the project folder first.")

    # 1. LLM batches (resumable)
    done = {}
    if RAW.exists():
        for line in RAW.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["key"]] = rec
    todo = [j for j in jobs() if j[0] not in done]
    print(f"{len(done)} batches already done, {len(todo)} to generate")
    with RAW.open("a", encoding="utf-8") as f:
        for i, (key, label, st, lang, desc, n) in enumerate(todo, 1):
            msgs, model = groq(PROMPT.format(n=n, desc=desc, lang=LANGS[lang]))
            print(f"[{i}/{len(todo)}] {key}: {len(msgs)} messages ({model})")
            if msgs:
                rec = {"key": key, "label": label, "scam_type": st, "language": lang,
                       "model": model, "messages": msgs}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done[key] = rec
            time.sleep(4)  # stay under the free-tier tokens-per-minute limit

    rows = []
    for rec in done.values():
        for m in rec["messages"]:
            src = "llm_hard_negative" if rec["key"].startswith("hardneg") else "llm"
            rows.append([m, rec["label"], rec["scam_type"], rec["language"], f"{src}:{rec['model']}"])

    # 2. UCI real English normal messages
    print("Downloading the UCI SMS Spam Collection...")
    with urllib.request.urlopen(UCI_URL, timeout=60) as resp:
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
    lines = z.read("SMSSpamCollection").decode("utf-8", errors="ignore").splitlines()
    ham = [l.split("\t", 1)[1] for l in lines if l.startswith("ham\t")]
    step = max(1, len(ham) // UCI_NORMAL_SAMPLE)
    rows += [[m, "normal", "", "english", "uci_sms_spam_collection"] for m in ham[::step][:UCI_NORMAL_SAMPLE]]

    # 3. de-duplicate, and drop anything too close to the test set
    test_norm = []
    if TEST.exists():
        with TEST.open(encoding="utf-8-sig") as f:
            test_norm = [normalise(r["text"]) for r in csv.DictReader(f)]
    seen, kept, dup, near_test = set(), [], 0, 0
    for r in rows:
        n = normalise(r[0])
        if not n or n in seen:
            dup += 1
            continue
        if any(too_similar(n, t) for t in test_norm):
            near_test += 1
            continue
        seen.add(n)
        kept.append(r)
    print(f"removed {dup} duplicates and {near_test} messages too similar to the test set")

    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "scam_type", "language", "source"])
        w.writerows(kept)

    from collections import Counter
    print(f"\nSaved {len(kept):,} messages to {OUT.relative_to(ROOT)}")
    print("by label:   ", dict(Counter(r[1] for r in kept)))
    print("by language:", dict(Counter(r[3] for r in kept)))
    print("scam types: ", dict(Counter(r[2] for r in kept if r[1] == "scam")))
    print("by source:  ", dict(Counter(r[4].split(":")[0] for r in kept)))


if __name__ == "__main__":
    main()
