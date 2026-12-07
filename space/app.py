"""Hugging Face Space entry point (Gradio SDK) for FraudShield.

Serves the FastAPI API (fraud_api.py) on port 7860, with a small Gradio page at / so the Space has a
home screen. Same setup as the medical NER Space.
"""
import os

# Hugging Face turns on Gradio's server-side rendering, which starts a Node server that grabs
# port 7860 before our API can. This app doesn't need SSR, so switch it off.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
import uvicorn

# ZeroGPU Spaces expect at least one @spaces.GPU function. This app runs on CPU (MuRIL is small,
# the agent's LLM runs on Groq), so this one only exists to satisfy that check.
try:
    import spaces

    @spaces.GPU
    def _gpu_check():
        return "ok"
except ImportError:  # running locally, or on CPU hardware
    pass

from fraud_api import app as api

with gr.Blocks(title="FraudShield API") as ui:
    gr.Markdown(
        "## FraudShield API\n"
        "Backend for the FraudShield demo on [anjalik112.github.io](https://anjalik112.github.io/#lab-fraud). "
        "Code: [github.com/Anjalik112/fraudshield](https://github.com/Anjalik112/fraudshield).\n\n"
        "- `POST /sms` with `{\"text\": \"...\"}`: scam SMS check (fine-tuned MuRIL, LLM only when risky)\n"
        "- `GET /cases`, `GET /case/{id}`: money-laundering cases found by the graph model\n"
        "- `POST /investigate` with `{\"case_id\": \"C003\"}`, then `GET /job/{id}`: the LangGraph investigator agent\n"
        "- `GET /health`, interactive docs at [/docs](/docs)"
    )

app = gr.mount_gradio_app(api, ui, path="/", ssr_mode=False)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
