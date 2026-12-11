"""Serveur MCP exposant l'outil ``sanitize_prompt``."""

from langgraph.errors import GraphRecursionError
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR

from pii_remover.agent import run_agent
from pii_remover.config import Settings
from pii_remover.tools import apply_anonymization, detect_pii

mcp = MCPServer("pii-remover")


@mcp.tool()
def sanitize_prompt(prompt: str) -> dict:
    """Retourne ``{sanitized, report, mapping}`` : le prompt sans ses PII.

    L'agent local lit le prompt et décide quoi masquer via ``finalize`` ;
    s'il échoue le serveur échoue fermé, s'il n'appelle jamais ``finalize``
    tous les candidats sont masqués.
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
    return holder.get("result") or apply_anonymization(prompt, None)


if __name__ == "__main__":
    mcp.run()
