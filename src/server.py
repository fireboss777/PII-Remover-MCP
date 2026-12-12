"""Serveur MCP exposant l'outil ``sanitize_prompt``."""

from langgraph.errors import GraphRecursionError
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR

from src.agent import run_agent
from src.config import Settings
from src.tools import apply_anonymization, detect_pii

mcp = MCPServer("PII-Remover-MCP")


@mcp.tool()
def sanitize_prompt(prompt: str) -> dict:
    """Retourne ``{sanitized, report, mapping}`` : le prompt sans ses PII.

    Tout est masqué par défaut : l'agent local ne peut qu'exclure un
    candidat avec justification (entry ``kept`` du report). Échec du LLM
    local → erreur MCP (échec fermé) ; finalize absent, exclusion sans
    justification ou plafond de tours → masquage total. Un balayage
    déterministe escalade au masquage total si une PII inattendue
    subsiste dans la sortie.
    """
    settings = Settings.from_env()
    # Détection préalable : une erreur déterministe échoue avant d'appeler le LLM.
    # Aucun fast-path : l'agent est lancé même quand rien n'est détecté.
    detect_pii(prompt)

    holder: dict = {}
    try:
        run_agent(prompt, settings, holder)
    except GraphRecursionError:
        # Plafond de tours : le LLM était disponible mais n'a jamais finalisé
        # → masquage total, pas une erreur MCP.
        return apply_anonymization(prompt, None)
    except Exception as exc:  # ConnectionError, openai.APIConnectionError, tout échec agent
        # Échec fermé : jamais de prompt non sanitisé en sortie.
        # La classe d'erreur distingue une panne réseau d'un autre bug.
        raise MCPError(
            INTERNAL_ERROR,
            f"LLM local indisponible sur {settings.base_url} ({type(exc).__name__})",
        ) from exc

    # finalize jamais appelé (réponse non conforme) → masquage total.
    result = holder.get("result") or apply_anonymization(prompt, None)
    return _sweep(result, prompt)


def _sweep(result: dict, prompt: str) -> dict:
    """Re-detect PII in the agent's output; escalate to mask-all on surprises.

    A hit whose text matches a declared veto (a ``kept`` entry) is allowed;
    anything else drops the veto and masks every candidate. Two passes max.
    """
    for _ in range(2):
        kept_texts = {
            prompt[entry["start"] : entry["end"]]
            for entry in result["report"]
            if entry["action"] == "kept"
        }
        unexpected = [
            candidate
            for candidate in detect_pii(result["sanitized"])
            if result["sanitized"][candidate.start : candidate.end] not in kept_texts
        ]
        if not unexpected:
            return result
        result = apply_anonymization(prompt, None)  # veto dropped: safety first
    return result


if __name__ == "__main__":
    mcp.run()
