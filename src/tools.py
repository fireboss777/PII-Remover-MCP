"""PII detection and deterministic anonymization over plain-text prompts."""

from dataclasses import dataclass

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    CryptoRecognizer,
    DateRecognizer,
    EmailRecognizer,
    IbanRecognizer,
    IpRecognizer,
    MacAddressRecognizer,
    PhoneRecognizer,
    UrlRecognizer,
    UuidRecognizer,
)
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig, RecognizerResult
from spacy.util import is_package

from src.config import Settings


FR_SPACY_MODEL = "fr_core_news_sm"


def _nlp_configuration() -> dict:
    """Build Presidio's NLP config: English always, French when installed.

    A missing French model must not break the engine (and must not trigger
    Presidio's auto-download either), so it joins the config only if spaCy
    reports it installed.
    """
    models = [{"lang_code": "en", "model_name": Settings.from_env().spacy_model}]
    if is_package(FR_SPACY_MODEL):
        models.append({"lang_code": "fr", "model_name": FR_SPACY_MODEL})
    return {
        "nlp_engine_name": "spacy",
        "models": models,
    }


_analyzer = AnalyzerEngine(
    nlp_engine=NlpEngineProvider(
        nlp_configuration=_nlp_configuration()
    ).create_engine()
)

# Pattern recognizers are single-language (they default to "en"): mirror the
# generic set for French so fr detection covers emails, phones, IBANs, cards…
for _cls in (
    CreditCardRecognizer,
    CryptoRecognizer,
    DateRecognizer,
    EmailRecognizer,
    IbanRecognizer,
    IpRecognizer,
    MacAddressRecognizer,
    PhoneRecognizer,
    UrlRecognizer,
    UuidRecognizer,
):
    _analyzer.registry.add_recognizer(_cls(supported_language="fr"))

_anonymizer = AnonymizerEngine()


@dataclass
class Candidate:
    id: int
    entity_type: str
    start: int
    end: int
    score: float
    excerpt: str


def detect_pii(prompt: str, language: str | None = None, threshold: float | None = None) -> list[Candidate]:
    """Return the PII spans found in *prompt*, ordered by position.

    ``language`` and ``threshold`` default to ``PII_LANGUAGE`` and
    ``PII_SCORE_THRESHOLD`` from the environment.
    """
    settings = Settings.from_env()
    results = _analyzer.analyze(
        prompt,
        language=language or settings.language,
        score_threshold=settings.score_threshold if threshold is None else threshold,
    )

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
