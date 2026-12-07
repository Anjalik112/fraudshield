"""FraudShield scam SMS detector: MuRIL first, big LLM only when MuRIL is unsure.

    from detector import ScamDetector
    d = ScamDetector("models/muril-scam-sms", threshold=0.9)
    d.classify("Your KYC expires today, update now bit.ly/x")
    # {'label': 'scam', 'scam_type': 'kyc', 'confidence': 0.99, 'decided_by': 'muril', ...}

Used by cascade_eval.py now, and by the API in a later phase.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from llm_zero_shot import SCAM_TYPES, ask, load_env

LLM_MODEL = "openai/gpt-oss-120b"
LOCAL_MODEL = Path(__file__).resolve().parent.parent / "models" / "muril-scam-sms"
HUB_MODEL = os.getenv("MURIL_MODEL", "anjalik11/muril-scam-sms")  # the fine-tuned model on Hugging Face


def default_model():
    """The local copy if it exists, otherwise the Hugging Face repo (downloaded and cached once)."""
    return str(LOCAL_MODEL) if (LOCAL_MODEL / "config.json").exists() else HUB_MODEL


class ScamDetector:
    def __init__(self, model_dir=None, threshold=0.9, use_llm=True):
        model_dir = model_dir or default_model()
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).eval()
        self.classes = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        # temperature from calibrate.py (1.0 = uncalibrated)
        cal = Path(model_dir) / "calibration.json"
        self.temperature = json.loads(cal.read_text())["temperature"] if cal.exists() else 1.0
        self.threshold = threshold
        self.use_llm = use_llm
        if use_llm:
            load_env()

    @torch.no_grad()
    def logits(self, texts, batch_size=32):
        """Raw MuRIL scores, shape (n, 11)."""
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(list(texts[i:i + batch_size]), truncation=True, max_length=128,
                           padding=True, return_tensors="pt")
            out.append(self.model(**enc).logits.float().numpy())
        return np.concatenate(out)

    def probabilities(self, texts, batch_size=32, temperature=None):
        """MuRIL class probabilities, shape (n, 11), after temperature scaling."""
        t = self.temperature if temperature is None else temperature
        z = self.logits(texts, batch_size) / t
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def from_muril(self, probs):
        """Turn one row of class probabilities into label, scam_type and confidence.

        Confidence is the probability of the predicted LABEL (all scam_* classes summed),
        because "is it a scam?" matters more than which kind.
        """
        p = {c: float(v) for c, v in zip(self.classes, probs)}
        scam = sum(v for c, v in p.items() if c.startswith("scam_"))
        by_label = {"scam": scam, "promo": p.get("promo", 0.0), "normal": p.get("normal", 0.0)}
        label = max(by_label, key=by_label.get)
        scam_type = max((c for c in p if c.startswith("scam_")), key=p.get)[5:] if label == "scam" else ""
        return {"label": label, "scam_type": scam_type, "confidence": round(by_label[label], 4)}

    def classify(self, text):
        t0 = time.perf_counter()
        res = self.from_muril(self.probabilities([text])[0])
        res.update(decided_by="muril", reason=None)
        if self.use_llm and res["confidence"] < self.threshold:
            out, _, _, _ = ask(LLM_MODEL, text)
            label = str(out.get("label", "")).lower()
            if label in ("scam", "promo", "normal"):
                st = str(out.get("scam_type", "")).lower()
                res.update(label=label, scam_type=(st if st in SCAM_TYPES else "other") if label == "scam" else "",
                           decided_by="llm", reason=out.get("reason"))
        res["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return res


if __name__ == "__main__":
    import sys
    d = ScamDetector()
    for text in sys.argv[1:] or ["Aapka KYC aaj expire ho raha hai, turant update karein: bit.ly/kyc9",
                                 "Rs 500 debited from A/c XX1234. Not you? Call the number on your card."]:
        print(d.classify(text), "|", text[:60])
