"""PII detection and deterministic anonymization over plain-text prompts."""

from dataclasses import dataclass

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

from src.config import Settings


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

_anonymizer = AnonymizerEngine()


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


def apply_anonymization(prompt: str, excluded_ids: set[int] | None = None, justification: str = "") -> dict:
    """Mask every candidate with typed placeholders, except the vetoed ones.

    ``excluded_ids`` keeps those candidates verbatim — they must carry a
    ``justification``; ``None`` masks everything. Returns
    ``{"sanitized", "report", "mapping"}``; the mapping (placeholder →
    original value) stays in memory only and must never be logged.
    """
    candidates = detect_pii(prompt)
    excluded = (excluded_ids or set()) & {c.id for c in candidates}

    counters: dict[str, int] = {}
    replacements = []
    for candidate in candidates:
        if candidate.id in excluded:
            continue
        counters[candidate.entity_type] = counters.get(candidate.entity_type, 0) + 1
        # Placeholder token: EMAIL_ADDRESS → EMAIL ([EMAIL_1]), IP_ADDRESS →
        # IP; every other type keeps its Presidio name (PHONE_NUMBER, URL…).
        token = candidate.entity_type.removesuffix("_ADDRESS")
        placeholder = f"[{token}_{counters[candidate.entity_type]}]"
        replacements.append((candidate, placeholder))

    sanitized = prompt
    # Right to left, so every remaining span keeps its original offsets.
    for candidate, placeholder in reversed(replacements):
        result = _anonymizer.anonymize(
            text=sanitized,
            analyzer_results=[
                RecognizerResult(
                    entity_type=candidate.entity_type,
                    start=candidate.start,
                    end=candidate.end,
                    score=candidate.score,
                )
            ],
            operators={
                candidate.entity_type: OperatorConfig(
                    "replace", {"new_value": placeholder}
                )
            },
        )
        sanitized = result.text

    report = []
    for candidate in candidates:
        entry = {
            "id": candidate.id,
            "type": candidate.entity_type,
            "start": candidate.start,
            "end": candidate.end,
        }
        if candidate.id in excluded:
            entry["action"] = "kept"
            entry["justification"] = justification
        else:
            entry["action"] = "masked"
        report.append(entry)

    return {
        "sanitized": sanitized,
        "report": report,
        "mapping": {
            placeholder: prompt[candidate.start : candidate.end]
            for candidate, placeholder in replacements
        },
    }
