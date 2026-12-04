"""Phase 2, Step 5: fix the shortcuts and label noise found in the generated training data.

Run (from C:\\personal\\fraudshield):   python sms\\clean_training_data.py
Reads sms/train_sms.csv, keeps the original as sms/train_sms_v1.csv, writes the cleaned
data back to sms/train_sms.csv, and lists every change in sms/cleaning_report.txt.

What error analysis found (validation 0.91 but test 0.78):
1. SHORTCUTS. In the LLM's scams, 79% contain a full "https://" link and 67% contain an
   "[OTP]" token. In the test scams: 0% and 0%. Real scams mostly use short links
   (bit.ly, wa.me) or just a phone number, and they ASK for your OTP rather than contain
   one. The model learned "https:// or [OTP] means scam", not what a scam is.
2. LABEL NOISE. Some "genuine" hard negatives read like scams: "account temporarily
   locked... call [NUMBER]", "card will be blocked if you do not verify". Labelled normal,
   they teach the model that threats plus a phone number are fine.

Fixes:
1. Rewrite every link (in every class, not only scams) into a random realistic form:
   full URL, bare domain, short link, or none. Then the link's FORMAT carries no label
   information and the model has to read the message.
2. Remove "OTP: [OTP]" tails from scams (the scam asks for the OTP; it doesn't print it).
3. Drop "normal" messages that contain a threat AND a phone number or link, so the
   normal class no longer contains scam-like messages. Dropped rows are listed in the report.
"""
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "train_sms.csv"
BACKUP = HERE / "train_sms_v1.csv"
REPORT = HERE / "cleaning_report.txt"
random.seed(42)

df = pd.read_csv(BACKUP if BACKUP.exists() else SRC, encoding="utf-8-sig").fillna("")
if not BACKUP.exists():
    df.to_csv(BACKUP, index=False, encoding="utf-8-sig")
before = df.copy()

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:in|com|co\.in|co|xyz|top|click|app|link|me|ly|io|net|org)/\S*)", re.I)
WORDS = ["kyc", "upd", "verify", "pay", "offer", "track", "secure", "help", "info", "go", "now", "app"]
SHORTENERS = ["bit.ly", "tinyurl.com", "rb.gy", "cutt.ly", "is.gd"]


def fake_link():
    w = random.choice(WORDS)
    code = "".join(random.choices("abcdefghijkmnpqrstuvwxyz23456789", k=random.randint(4, 7)))
    form = random.choices(["short", "bare", "full", "wa"], weights=[45, 25, 20, 10])[0]
    if form == "short":
        return f"{random.choice(SHORTENERS)}/{code}"
    if form == "bare":
        return f"{w}-{code}.{random.choice(['in', 'com', 'co.in', 'xyz'])}"
    if form == "wa":
        return "wa.me/[NUMBER]"
    return f"https://{w}{code}.{random.choice(['in', 'com', 'co.in'])}/{w}"


def rewrite_links(text):
    def sub(m):
        trailing = m.group(0)[-1] if m.group(0)[-1] in ".,)!" else ""
        return ("" if random.random() < 0.15 else fake_link()) + trailing
    out = URL_RE.sub(sub, text)
    return re.sub(r"\s{2,}", " ", out).strip()


OTP_TAIL = re.compile(r"[\s.,;:-]*(?:and\s+)?(?:enter\s+|send\s+|share\s+)?(?:OTP|otp)\s*[:=\-]?\s*\[OTP\]\.?", re.I)
THREAT = re.compile(r"\b(block|blocked|locked|suspend|suspended|disconnect|disconnected|deactivat|cut|band|kaat|arrest|verify your identity)", re.I)
CONTACT = re.compile(r"\[NUMBER\]|https?://|bit\.ly|wa\.me|www\.", re.I)

changes = Counter()
dropped = []
rows = []
for _, r in df.iterrows():
    text, label, source = r["text"], r["label"], r["source"]
    if source.startswith("llm"):
        new = rewrite_links(text)
        if new != text:
            changes["links rewritten"] += 1
        if label == "scam":
            new2 = OTP_TAIL.sub("", new).strip()
            if new2 != new:
                changes["[OTP] removed from scam"] += 1
            new = new2
        text = new
    if label == "normal" and source.startswith("llm") and THREAT.search(text) and CONTACT.search(text):
        dropped.append(text)
        changes["scam-like 'normal' dropped"] += 1
        continue
    rows.append({**r, "text": text})

out = pd.DataFrame(rows).drop_duplicates("text")
out.to_csv(SRC, index=False, encoding="utf-8-sig")


def share(d, label, pat):
    x = d[d["label"] == label]["text"]
    return f"{x.str.contains(pat, regex=True).mean():.2f}"


lines = [f"rows: {len(before):,} -> {len(out):,}", *[f"{k}: {v}" for k, v in changes.items()], "",
         "Shortcut check (share of messages):", f"{'':<14}{'before scam':>12}{'after scam':>12}{'after normal':>14}"]
for name, pat in [("https://", r"https?://"), ("[OTP]", r"\[OTP\]"), ("short link", r"bit\.ly|tinyurl|rb\.gy|cutt\.ly|is\.gd|wa\.me")]:
    lines.append(f"{name:<14}{share(before, 'scam', pat):>12}{share(out, 'scam', pat):>12}{share(out, 'normal', pat):>14}")
lines += ["", f"Dropped 'normal' messages ({len(dropped)}): threat + phone/link, too close to a scam to call normal"]
lines += [f"  - {t[:150]}" for t in dropped]
text = "\n".join(lines)
REPORT.write_text(text, encoding="utf-8")
print(text[:2500])
print(f"\nSaved sms/train_sms.csv (original kept as sms/train_sms_v1.csv) and sms/cleaning_report.txt")
