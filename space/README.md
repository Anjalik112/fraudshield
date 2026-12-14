---
title: FraudShield API
emoji: 🛡️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.10"
app_file: app.py
pinned: false
license: mit
short_description: Scam SMS detector and money-laundering investigator agent
---

Backend for the FraudShield demo on [anjalik112.github.io](https://anjalik112.github.io/#lab-fraud).
Code: [github.com/Anjalik112/fraudshield](https://github.com/Anjalik112/fraudshield).

- `POST /sms` `{"text": "..."}`: fine-tuned MuRIL ([askulkarni/muril-scam-sms](https://huggingface.co/askulkarni/muril-scam-sms))
  classifies the SMS as scam / promo / normal; if MuRIL says normal or promo but the message has a link or
  phone number, `openai/gpt-oss-120b` on Groq checks it (the "risk rule" from Phase 2).
- `GET /cases`, `GET /case/{id}`: laundering cases from the graph model (Phase 3), with the past hit rate,
  the money-flow pattern, a saved agent report and the dataset's label.
- `POST /investigate` `{"case_id": "C003"}` then `GET /job/{job_id}`: the LangGraph investigator agent
  (Phase 4) on `openai/gpt-oss-20b`, with each tool call streamed as it happens.
- `GET /health`: what is loaded and how much of today's Groq budget is used.

LLM routing for the agent (each result says who answered, in `answered_by`):
today's cache → Groq `gpt-oss-20b` → Groq `gpt-oss-120b` → the saved real report for the case. When the free
quota is used up, visitors get the saved report with a note, never an error.

Interview mode: open the portfolio with `?interview`, type the code, and that one investigation runs on
AWS Bedrock (`openai.gpt-oss-120b-1:0`), capped at `DAILY_BEDROCK` runs a day. Without the code Bedrock is never called.

Files: `agent/` and `sms/` are copied from the repo; `data/aml/cases.duckdb` is built by
`agent/build_case_db.py`.
Secrets: `GROQ_API_KEY`; for interview mode also `INTERVIEW_CODE` and `AWS_BEARER_TOKEN_BEDROCK`
(optional variables: `BEDROCK_REGION`, default us-west-2; `DAILY_BEDROCK`, default 10).
