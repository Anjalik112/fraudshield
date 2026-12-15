"""One Bedrock report request for one case, saving the raw HTTP answer, to see why reports fail to parse.

    python agent/debug_bedrock_json.py C042        (needs AWS_BEARER_TOKEN_BEDROCK; about $0.002)

Writes reports/eval_v3/debug_raw_<case>.json and prints what the parser makes of it.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
import llm as L  # noqa: E402
from agent import REPORT_PROMPT, SYSTEM, view  # noqa: E402
from tools import Investigator  # noqa: E402

case_id = sys.argv[1] if len(sys.argv) > 1 else "C042"
raw = []
_post = requests.post


def spy(*a, **k):
    r = _post(*a, **k)
    raw.append({"status": r.status_code, "sent_response_format": k.get("json", {}).get("response_format"),
                "body": r.text})
    return r


L.requests.post = spy
inv = Investigator()
case = inv.get_case(case_id)
bundle = {"get_case": case, "alert_statistics": inv.alert_statistics(case_id), "match_typology": inv.match_typology(case_id)}
busiest = pd.Series([t["src"] for t in case["transfers"]] + [t["dst"] for t in case["transfers"]]).value_counts()
for a in busiest.index[:3]:
    bundle[f"account_history {a}"] = inv.account_history(a)
pasted = "\n".join(f"{k}: {view(v, 1100)}" for k, v in bundle.items())
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Case {case_id}. Tool results:\n{pasted}\n\n{REPORT_PROMPT}"}]

llm = L.LLM(provider="bedrock")
out = llm.chat(msgs, json_mode=True)
content = out.get("content")
try:
    L.parse_json(content)
    verdict = "parsed OK"
except Exception as e:
    verdict = f"PARSE FAILED: {type(e).__name__}: {e}"
path = Path(f"reports/eval_v3/debug_raw_{case_id}.json")
path.write_text(json.dumps({"calls": raw, "content_after_strip": content, "verdict": verdict}, indent=2), encoding="utf-8")
print(verdict)
print("content starts:", repr((content or "")[:300]))
print("content ends:  ", repr((content or "")[-200:]))
print("raw answer saved to", path)
