"""Local deep agent that vetoes false positives via ``finalize``."""

from collections.abc import Callable

from deepagents import (
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.chat_models import init_chat_model

from src.config import Settings
from src.tools import apply_anonymization, detect_pii

# No subagent spawning: strip the `task` tool from every openai-provider
# model (our local endpoints). Beta API, but deepagents is pinned.
register_harness_profile(
    "openai",
    HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
)

SYSTEM_PROMPT = """You strip PII from the user's prompt, in three steps:
1. Call detect_pii on the prompt to list the candidates (id, type, excerpt).
2. Every candidate is masked by default. You may only VETO a candidate you are confident is a false positive (brand names, generic numbers), and only with a short justification.
3. Call finalize with the ids to veto and that justification. Ids must come from detect_pii on the original prompt; unknown ids and vetoes without a justification are ignored — they lead to MORE masking, never less. Each call redoes the whole anonymization of the original prompt; the last call wins.
Always call finalize at least once before you answer."""


def make_finalize(holder: dict) -> Callable[..., str]:
    """Build the ``finalize`` tool.

    Each call redoes the anonymization of the original prompt
    (``holder["prompt"]``) with every candidate masked except the vetoed
    ones, and writes ``{"sanitized", "report", "mapping"}`` into
    ``holder["result"]`` — the last call wins and is always a complete,
    self-consistent result. Returns the sanitized text.
    """

    def finalize(excluded_ids: list[int] = [], justification: str = "") -> str:
        """Veto the given detect_pii candidate ids (kept verbatim); returns
        the sanitized text.

        Ids not returned by a fresh detect_pii run are ignored, and a veto
        without a justification is ignored too: both lead to more masking.
        """
        # Always anonymize the ORIGINAL prompt from scratch: single numbering,
        # full mapping — a later call can never lose earlier mapping entries.
        prompt = holder.get("prompt", "")
        valid_ids = {c.id for c in detect_pii(prompt)} & set(excluded_ids)
        if not justification.strip():
            valid_ids = set()  # an unjustified veto is no veto at all
        holder["result"] = apply_anonymization(prompt, valid_ids, justification)
        return holder["result"]["sanitized"]

    return finalize


def _build_agent(model, finalize):
    """Build the deep agent graph around *model* and the ``finalize`` tool."""
    return create_deep_agent(
        model=model,
        tools=[detect_pii, finalize],
        system_prompt=SYSTEM_PROMPT,
        # Deny-all: a prompt from an untrusted source must never touch files.
        permissions=[
            FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny")
        ],
        # with_config merges with deepagents' defaults (recursion_limit 9999):
        # 30 steps bounds a tool-looping local model instead of hanging for hours.
    ).with_config({"recursion_limit": 30})


def run_agent(prompt: str, settings: Settings, holder: dict) -> None:
    """Run the local agent on *prompt*; the agent writes ``holder["result"]``
    by calling ``finalize`` at least once."""
    holder["prompt"] = prompt
    finalize = make_finalize(holder)
    model = init_chat_model(
        settings.model,
        model_provider="openai",
        base_url=settings.base_url,
        api_key=settings.api_key,
        # Local OpenAI-compatible endpoints only speak chat completions.
        use_responses_api=False,
    )
    _build_agent(model, finalize).invoke({"messages": [{"role": "user", "content": prompt}]})
