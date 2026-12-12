"""End-to-end test against a real local OpenAI-compatible LLM (llama.cpp).

Skipped automatically when no endpoint answers. Run it with:

    uv run pytest -m e2e

Set ``E2E_BASE_URL`` to point somewhere other than the llama.cpp default.
"""

import json
import os
import re
import urllib.request

import pytest

from src.server import sanitize_prompt
from src.tools import detect_pii

BASE_URL = os.environ.get("E2E_BASE_URL", "http://localhost:8080/v1")

PROMPT = (
    "Hi, I'm Jane Doe. Please send the invoice to jane.doe@acme.com "
    "or call me at +1 415-555-0123 before Friday."
)


def _endpoint_alive() -> bool:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/models", timeout=2) as resp:
            return resp.status == 200
    except OSError:
        return False


def _model_id() -> str:
    with urllib.request.urlopen(f"{BASE_URL}/models", timeout=5) as resp:
        return json.load(resp)["data"][0]["id"]


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not _endpoint_alive(), reason=f"no local LLM endpoint at {BASE_URL}"),
]


def test_sanitize_prompt_end_to_end(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", "local")
    monkeypatch.setenv("PII_MODEL", _model_id())

    result = sanitize_prompt(PROMPT)

    assert set(result) == {"sanitized", "report", "mapping"}
    # The whole pipeline really ran: candidates were found and masked.
    assert result["report"], "nothing was masked"
    assert result["mapping"], "mapping is empty"
    # Roundtrip: every original value comes from the prompt, every
    # placeholder is in the sanitized output.
    assert all(value in PROMPT for value in result["mapping"].values())
    assert all(key in result["sanitized"] for key in result["mapping"])
    assert re.search(r"\[(EMAIL|PHONE_NUMBER)_\d+\]", result["sanitized"])
    # No unexpected PII left: declared vetoes may remain, nothing else.
    kept_texts = {
        PROMPT[entry["start"] : entry["end"]]
        for entry in result["report"]
        if entry["action"] == "kept"
    }
    unexpected = [
        candidate
        for candidate in detect_pii(result["sanitized"])
        if result["sanitized"][candidate.start : candidate.end] not in kept_texts
    ]
    assert unexpected == []
