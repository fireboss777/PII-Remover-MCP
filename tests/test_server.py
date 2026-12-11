import asyncio

import httpx
import openai
import pytest

from langgraph.errors import GraphRecursionError
from mcp.shared.exceptions import MCPError

from pii_remover.agent import make_finalize
from pii_remover.server import mcp, sanitize_prompt
from pii_remover.tools import detect_pii

PROMPT = "My phone number is 415-555-0123 and my email is jane@company.org."
CLEAN_PROMPT = "The weather is lovely and the sky is blue."


def test_sanitize_prompt_is_registered_as_mcp_tool():
    tools = asyncio.run(mcp.list_tools())
    assert "sanitize_prompt" in {tool.name for tool in tools}


def test_agent_calling_finalize_returns_its_decision(monkeypatch):
    def fake_run(prompt, settings, holder):
        holder["prompt"] = prompt
        phone_id = next(c.id for c in detect_pii(prompt) if c.entity_type == "PHONE_NUMBER")
        make_finalize(holder)([phone_id])  # agent chooses to mask the phone only

    monkeypatch.setattr("pii_remover.server.run_agent", fake_run)

    result = sanitize_prompt(PROMPT)

    assert set(result) == {"sanitized", "report", "mapping"}
    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" in result["sanitized"]  # the agent's choice is honored
    assert result["report"] == [
        {
            "id": 1,
            "type": "PHONE_NUMBER",
            "start": PROMPT.index("415-555-0123"),
            "end": PROMPT.index("415-555-0123") + len("415-555-0123"),
            "action": "masked",
        }
    ]
    assert result["mapping"] == {"[PHONE_NUMBER_1]": "415-555-0123"}


def test_runner_without_finalize_masks_every_candidate(monkeypatch):
    monkeypatch.setattr(
        "pii_remover.server.run_agent",
        lambda prompt, settings, holder: None,  # answers but never calls finalize
    )

    result = sanitize_prompt(PROMPT)

    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" not in result["sanitized"]
    assert len(result["report"]) == 2
    assert set(result["mapping"].values()) == {"415-555-0123", "jane@company.org"}


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("connection refused"),
        openai.APIConnectionError(
            message="connection refused",
            request=httpx.Request("POST", "http://llm-local.test:1234/v1/chat/completions"),
        ),
    ],
    ids=["builtin-ConnectionError", "openai-APIConnectionError"],
)
def test_runner_failure_fails_closed_with_base_url(monkeypatch, error):
    base_url = "http://llm-local.test:1234/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)

    def boom(prompt, settings, holder):
        raise error

    monkeypatch.setattr("pii_remover.server.run_agent", boom)

    with pytest.raises(MCPError) as excinfo:
        sanitize_prompt(PROMPT)  # no return value: fail closed, never a prompt

    assert base_url in str(excinfo.value)
    # the exception class names non-connection bugs instead of misattributing them
    assert type(error).__name__ in str(excinfo.value)


def test_turn_ceiling_masks_every_candidate(monkeypatch):
    # The turn ceiling means the LLM was available but never finalized:
    # mask-all output, not an MCPError.
    def ceiling(prompt, settings, holder):
        raise GraphRecursionError("Recursion limit of 30 reached")

    monkeypatch.setattr("pii_remover.server.run_agent", ceiling)

    result = sanitize_prompt(PROMPT)

    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" not in result["sanitized"]
    assert len(result["report"]) == 2
    assert set(result["mapping"].values()) == {"415-555-0123", "jane@company.org"}


def test_clean_prompt_still_invokes_runner_once(monkeypatch):
    calls = []

    monkeypatch.setattr(
        "pii_remover.server.run_agent",
        lambda prompt, settings, holder: calls.append(prompt),
    )

    result = sanitize_prompt(CLEAN_PROMPT)

    assert calls == [CLEAN_PROMPT]  # no deterministic fast-path skip
    assert result == {"sanitized": CLEAN_PROMPT, "report": [], "mapping": {}}
