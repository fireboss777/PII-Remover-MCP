"""Local deep agent that decides which detected PII to mask via ``finalize``."""

from collections.abc import Callable

from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model

from pii_remover.config import Settings
from pii_remover.tools import apply_anonymization, detect_pii

SYSTEM_PROMPT = """You strip PII from the user's prompt, in four steps:
1. Call detect_pii on the prompt to list the candidates (id, type, excerpt).
2. Decide which candidates are real PII; ignore obvious false positives such as brand names.
3. Call finalize with the ids to mask. Ids must come from detect_pii: if none is valid, finalize masks every candidate. It returns the sanitized text.
4. Health-check: call detect_pii on that sanitized text. If PII remains, call finalize again with the new ids — the last finalize call wins.
Always call finalize at least once before you answer."""


def make_finalize(holder: dict) -> Callable[[list[int]], str]:
    """Build the ``finalize`` tool.

    Masks the selected candidates of the latest text (the original prompt,
    then each previous sanitized revision) and writes
    ``{"sanitized", "report", "mapping"}`` into ``holder["result"]`` — the
    last call wins. Returns the sanitized text for the agent's health-check.
    """

    def finalize(selected_ids: list[int]) -> str:
        """Mask the selected detect_pii candidate ids; returns the sanitized text.

        Ids not returned by a fresh detect_pii run are ignored; if none of
        the given ids is valid, every candidate is masked.
        """
        # Work on the latest revision so a second (correcting) call masks the
        # ids the agent just detected on the sanitized text, not stale ones.
        prompt = holder["result"]["sanitized"] if "result" in holder else holder["prompt"]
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
    )
    agent.invoke({"messages": [{"role": "user", "content": prompt}]})
