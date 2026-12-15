"""parse_json must read every answer shape the models actually send."""
import json
from pathlib import Path

import pytest

from llm import _strip_reasoning, parse_json

FIX = Path(__file__).parent / "fixtures"


def test_real_bedrock_answer_with_reasoning_and_doubled_brace():
    # a real gpt-oss-120b answer from Bedrock (JSON mode): <reasoning>...</reasoning> then "{\n{ ... }"
    raw = json.loads((FIX / "bedrock_gptoss_answer.json").read_text(encoding="utf-8"))["content"]
    report = parse_json(_strip_reasoning(raw))
    assert report["case_id"] == "C042" and report["decision"] == "file_SAR"


@pytest.mark.parametrize("text", [
    '{"decision": "close"}',
    '```json\n{"decision": "close"}\n```',
    'Here is the report:\n{"decision": "close"}\nThanks.',
    '{\n{"decision": "close"}',
    '{{"decision": "close"}}',
])
def test_answer_shapes(text):
    assert parse_json(text)["decision"] == "close"


def test_no_json_raises():
    with pytest.raises(ValueError):
        parse_json("I cannot decide this case.")
