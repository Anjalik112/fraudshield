# FraudShield API: the same FastAPI app the Hugging Face Space runs, as a plain container.
#   docker compose up --build        (API on :7860, Prometheus on :9090)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface FRAUDSHIELD_DB=/data/cases.duckdb
WORKDIR /app

# CPU-only torch first (the default wheel bundles CUDA and is ~2 GB larger)
RUN pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
COPY space/requirements.txt .
RUN pip install -r requirements.txt uvicorn fastapi

COPY space/ .
COPY models/aml_xgb_graph.json models/aml_xgb_graph.json

# run as a normal user, not root
RUN useradd -m app && mkdir -p /cache /data && chown -R app /app /cache
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uvicorn", "fraud_api:app", "--host", "0.0.0.0", "--port", "7860"]
