"""Local deep agent that decides which detected PII to mask via ``finalize``."""

from collections.abc import Callable

from deepagents import FilesystemPermission, create_deep_agent
from langchain.chat_models import init_chat_model

from pii_remover.config import Settings
from pii_remover.tools import apply_anonymization, detect_pii

SYSTEM_PROMPT = """You strip PII from the user's prompt, in four steps:
1. Call detect_pii on the prompt to list the candidates (id, type, excerpt).
2. Decide which candidates are real PII; ignore obvious false positives such as brand names.
3. Call finalize with the ids to mask. Ids must come from detect_pii on the original prompt: if none is valid, finalize masks every candidate. It returns the sanitized text.
4. Health-check: call detect_pii on the sanitized text. If PII remains, call finalize again with more ids from detect_pii on the original prompt (detection is deterministic — the same ids you already saw). Each call redoes the whole anonymization of the original prompt; the last finalize call wins.
Always call finalize at least once before you answer."""


def make_finalize(holder: dict) -> Callable[[list[int]], str]:
    """Build the ``finalize`` tool.

    Each call redoes the anonymization of the original prompt
    (``holder["prompt"]``) with the selected candidates and writes
    ``{"sanitized", "report", "mapping"}`` into ``holder["result"]`` — the
    last call wins and is always a complete, self-consistent result.
    Returns the sanitized text for the agent's health-check.
    """

    def finalize(selected_ids: list[int]) -> str:
        """Mask the selected detect_pii candidate ids; returns the sanitized text.

        Ids not returned by a fresh detect_pii run are ignored; if none of
        the given ids is valid, every candidate is masked.
        """
        # Always anonymize the ORIGINAL prompt from scratch: single numbering,
        # full mapping — a later call can never lose earlier mapping entries.
        prompt = holder.get("prompt", "")
        valid_ids = {c.id for c in detect_pii(prompt)} & set(selected_ids)
        # No valid id (hallucinated or empty selection) → mask everything.
        holder["result"] = apply_anonymization(prompt, valid_ids or None)
        return holder["result"]["sanitized"]

    return finalize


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
    agent = create_deep_agent(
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
    agent.invoke({"messages": [{"role": "user", "content": prompt}]})
