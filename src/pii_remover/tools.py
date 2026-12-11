"""PII detection over plain-text prompts, built on Microsoft Presidio."""

from dataclasses import dataclass

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

from pii_remover.config import Settings


def _nlp_configuration() -> dict:
    """Build Presidio's NLP config from the SPACY_MODEL setting."""
    return {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": Settings.from_env().spacy_model}],
    }


_analyzer = AnalyzerEngine(
    nlp_engine=NlpEngineProvider(
        nlp_configuration=_nlp_configuration()
    ).create_engine()
)


@dataclass
class Candidate:
    id: int
    entity_type: str
    start: int
    end: int
    score: float
    excerpt: str


def detect_pii(prompt: str) -> list[Candidate]:
    """Return the PII spans found in *prompt*, ordered by position."""
    results = _analyzer.analyze(prompt, language="en", score_threshold=0.5)

    # Keep the strongest spans only: e.g. the domain inside an email address
    # is also matched as a URL, but describes the same source text.
    kept = []
    for result in sorted(results, key=lambda r: (-r.score, r.start)):
        if not any(k.start <= result.start and result.end <= k.end for k in kept):
            kept.append(result)
    kept.sort(key=lambda r: r.start)

    return [
        Candidate(
            id=i,
            entity_type=result.entity_type,
            start=result.start,
            end=result.end,
            score=result.score,
            excerpt=prompt[result.start : result.end][:50],
        )
        for i, result in enumerate(kept, start=1)
    ]
