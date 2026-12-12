import asyncio

import httpx
import openai
import pytest

from langgraph.errors import GraphRecursionError
from mcp.shared.exceptions import MCPError

from src.agent import make_finalize
from src.server import mcp, sanitize_prompt
from src.tools import detect_pii

PROMPT = "My phone number is 415-555-0123 and my email is jane@company.org."
CLEAN_PROMPT = "The weather is lovely and the sky is blue."


def test_sanitize_prompt_is_registered_as_mcp_tool():
    tools = asyncio.run(mcp.list_tools())
    assert "sanitize_prompt" in {tool.name for tool in tools}


def test_agent_calling_finalize_returns_its_decision(monkeypatch):
    def fake_run(prompt, settings, holder):
        holder["prompt"] = prompt
        email_id = next(c.id for c in detect_pii(prompt) if c.entity_type == "EMAIL_ADDRESS")
        # the agent vetoes the email as a false positive, with a justification
        make_finalize(holder)([email_id], justification="public support inbox")

    monkeypatch.setattr("src.server.run_agent", fake_run)

    result = sanitize_prompt(PROMPT)

    assert set(result) == {"sanitized", "report", "mapping"}
    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" in result["sanitized"]  # the agent's veto is honored
    assert result["report"] == [
        {
            "id": 1,
            "type": "PHONE_NUMBER",
            "start": PROMPT.index("415-555-0123"),
            "end": PROMPT.index("415-555-0123") + len("415-555-0123"),
            "action": "masked",
        },
        {
            "id": 2,
            "type": "EMAIL_ADDRESS",
            "start": PROMPT.index("jane@company.org"),
            "end": PROMPT.index("jane@company.org") + len("jane@company.org"),
            "action": "kept",
            "justification": "public support inbox",
        },
    ]
    assert result["mapping"] == {"[PHONE_NUMBER_1]": "415-555-0123"}


def test_tool_docstring_describes_veto_semantics():
    # The docstring is the MCP tool's public contract: clients surface it,
    # so it must describe mask-by-default + veto, not the old selection model.
    doc = sanitize_prompt.__doc__ or ""
    assert "masqué par défaut" in doc
    assert "exclure" in doc
    assert "balayage" in doc


def test_sweep_keeps_legitimate_vetoes(monkeypatch):
    def vetoing_run(prompt, settings, holder):
        holder["prompt"] = prompt
        email_id = next(c.id for c in detect_pii(prompt) if c.entity_type == "EMAIL_ADDRESS")
        make_finalize(holder)([email_id], justification="public support inbox")

    monkeypatch.setattr("src.server.run_agent", vetoing_run)

    result = sanitize_prompt(PROMPT)

    # the sweep re-detects the kept email but recognizes the declared veto
    assert "jane@company.org" in result["sanitized"]
    assert any(entry["action"] == "kept" for entry in result["report"])


def test_sweep_escalates_to_mask_all_on_unexpected_leftover(monkeypatch):
    def leaky_run(prompt, settings, holder):
        # a result that forgot the email — and declared no veto for it
        holder["prompt"] = prompt
        holder["result"] = {
            "sanitized": "My phone number is [PHONE_NUMBER_1] "
            "and my email is jane@company.org.",
            "report": [
                {
                    "id": 1,
                    "type": "PHONE_NUMBER",
                    "start": PROMPT.index("415-555-0123"),
                    "end": PROMPT.index("415-555-0123") + len("415-555-0123"),
                    "action": "masked",
                }
            ],
            "mapping": {"[PHONE_NUMBER_1]": "415-555-0123"},
        }

    monkeypatch.setattr("src.server.run_agent", leaky_run)

    result = sanitize_prompt(PROMPT)

    # unexpected hit → the veto is dropped and everything is masked
    assert "jane@company.org" not in result["sanitized"]
    assert "[EMAIL_1]" in result["sanitized"]
    assert len(result["report"]) == 2
    assert set(result["mapping"].values()) == {"415-555-0123", "jane@company.org"}


def test_runner_without_finalize_masks_every_candidate(monkeypatch):
    monkeypatch.setattr(
        "src.server.run_agent",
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

    monkeypatch.setattr("src.server.run_agent", boom)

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

    monkeypatch.setattr("src.server.run_agent", ceiling)

    result = sanitize_prompt(PROMPT)

    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" not in result["sanitized"]
    assert len(result["report"]) == 2
    assert set(result["mapping"].values()) == {"415-555-0123", "jane@company.org"}


def test_clean_prompt_still_invokes_runner_once(monkeypatch):
    calls = []

    monkeypatch.setattr(
        "src.server.run_agent",
        lambda prompt, settings, holder: calls.append(prompt),
    )

    result = sanitize_prompt(CLEAN_PROMPT)

    assert calls == [CLEAN_PROMPT]  # no deterministic fast-path skip
    assert result == {"sanitized": CLEAN_PROMPT, "report": [], "mapping": {}}
