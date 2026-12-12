import logging

import pytest
from spacy.util import is_package

from src.tools import (
    _nlp_configuration,
    apply_anonymization,
    detect_pii,
)

PROMPT_WITH_PII = "My phone number is 415-555-0123 and my email is jane@company.org."
CLEAN_PROMPT = "The weather is lovely and the sky is blue."


def test_detect_pii_finds_email_and_phone():
    candidates = detect_pii(PROMPT_WITH_PII)
    assert len(candidates) == 2
    assert {c.entity_type for c in candidates} == {"EMAIL_ADDRESS", "PHONE_NUMBER"}
    assert [c.id for c in candidates] == [1, 2]


def test_candidates_sorted_by_position_with_source_excerpt():
    candidates = detect_pii(PROMPT_WITH_PII)
    assert [c.start for c in candidates] == sorted(c.start for c in candidates)
    for c in candidates:
        assert c.excerpt == PROMPT_WITH_PII[c.start : c.end][:50]
        assert len(c.excerpt) <= 50


def test_clean_prompt_returns_no_candidates():
    assert detect_pii(CLEAN_PROMPT) == []


def test_long_entity_excerpt_is_truncated_to_50_chars():
    long_url = "https://example.com/reports/2026/q4/quarterly-summary-final-v2.pdf"
    candidates = detect_pii(f"Download the file at {long_url} if needed.")
    urls = [c for c in candidates if c.entity_type == "URL"]
    assert urls, "long URL should be detected"
    assert len(urls[0].excerpt) == 50
    assert urls[0].excerpt == long_url[:50]


def test_nlp_config_defaults_to_settings_spacy_model(monkeypatch):
    monkeypatch.delenv("SPACY_MODEL", raising=False)
    config = _nlp_configuration()
    assert config["nlp_engine_name"] == "spacy"
    assert config["models"][0] == {"lang_code": "en", "model_name": "en_core_web_sm"}


def test_nlp_config_adds_french_only_when_the_model_is_installed():
    config = _nlp_configuration()
    fr_models = [m for m in config["models"] if m["lang_code"] == "fr"]
    assert bool(fr_models) == is_package("fr_core_news_sm")
    if fr_models:
        assert fr_models[0]["model_name"] == "fr_core_news_sm"


def test_nlp_config_honors_spacy_model_env_override(monkeypatch):
    monkeypatch.setenv("SPACY_MODEL", "en_core_web_md")
    assert _nlp_configuration()["models"][0]["model_name"] == "en_core_web_md"


def test_detect_pii_passes_language_and_threshold_to_analyzer(monkeypatch):
    monkeypatch.setenv("PII_LANGUAGE", "fr")
    monkeypatch.setenv("PII_SCORE_THRESHOLD", "0.25")
    captured: dict = {}

    class StubAnalyzer:
        def analyze(self, text, language, score_threshold):
            captured.update(language=language, score_threshold=score_threshold)
            return []

    monkeypatch.setattr("src.tools._analyzer", StubAnalyzer())
    assert detect_pii("hello") == []
    assert captured == {"language": "fr", "score_threshold": 0.25}


def test_detect_pii_explicit_params_override_settings(monkeypatch):
    monkeypatch.setenv("PII_LANGUAGE", "fr")
    captured: dict = {}

    class StubAnalyzer:
        def analyze(self, text, language, score_threshold):
            captured.update(language=language, score_threshold=score_threshold)
            return []

    monkeypatch.setattr("src.tools._analyzer", StubAnalyzer())
    detect_pii("hello", language="en", threshold=0.9)
    assert captured == {"language": "en", "score_threshold": 0.9}


@pytest.mark.skipif(
    not is_package("fr_core_news_sm"), reason="fr_core_news_sm not installed"
)
def test_french_detection_finds_phone_and_email():
    prompt = "Appelez le 06 12 34 56 78 ou ecrivez a contact@exemple.fr."

    candidates = detect_pii(prompt, language="fr")

    types = {c.entity_type for c in candidates}
    assert "EMAIL_ADDRESS" in types
    assert "PHONE_NUMBER" in types


def test_anonymization_masks_email_with_typed_placeholder_and_mapping_roundtrip():
    email = next(c for c in detect_pii(PROMPT_WITH_PII) if c.entity_type == "EMAIL_ADDRESS")
    original = PROMPT_WITH_PII[email.start : email.end]

    result = apply_anonymization(PROMPT_WITH_PII, None)

    assert "[EMAIL_1]" in result["sanitized"]
    assert original not in result["sanitized"]
    # roundtrip: placeholder resolves back to the exact original value
    assert result["mapping"]["[EMAIL_1]"] == original


def test_two_emails_get_sequential_placeholders_numbered_per_type():
    prompt = "Write to jane@company.org or support@company.org for details."

    result = apply_anonymization(prompt, None)

    assert "[EMAIL_1]" in result["sanitized"]
    assert "[EMAIL_2]" in result["sanitized"]
    # numbering follows position order
    assert result["sanitized"].index("[EMAIL_1]") < result["sanitized"].index("[EMAIL_2]")
    assert result["mapping"] == {
        "[EMAIL_1]": "jane@company.org",
        "[EMAIL_2]": "support@company.org",
    }


def test_excluded_candidate_is_kept_with_justification():
    phone = next(c for c in detect_pii(PROMPT_WITH_PII) if c.entity_type == "PHONE_NUMBER")
    email = next(c for c in detect_pii(PROMPT_WITH_PII) if c.entity_type == "EMAIL_ADDRESS")

    result = apply_anonymization(PROMPT_WITH_PII, {phone.id}, justification="real work number")

    # the vetoed candidate stays verbatim, everything else is masked
    assert "415-555-0123" in result["sanitized"]
    assert "jane@company.org" not in result["sanitized"]
    assert "[EMAIL_1]" in result["sanitized"]
    # mapping only holds masked values
    assert result["mapping"] == {"[EMAIL_1]": "jane@company.org"}
    # report covers every candidate in position order
    assert result["report"] == [
        {
            "id": phone.id,
            "type": "PHONE_NUMBER",
            "start": phone.start,
            "end": phone.end,
            "action": "kept",
            "justification": "real work number",
        },
        {
            "id": email.id,
            "type": "EMAIL_ADDRESS",
            "start": email.start,
            "end": email.end,
            "action": "masked",
        },
    ]


def test_invalid_excluded_id_is_ignored():
    result = apply_anonymization(PROMPT_WITH_PII, {999}, justification="whatever")

    assert all(entry["action"] == "masked" for entry in result["report"])
    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" not in result["sanitized"]


def test_original_values_never_appear_in_logs(caplog):
    # Root DEBUG must be the inner at_level: it also raises the caplog handler
    # level, which an outer at_level would otherwise override.
    with caplog.at_level(logging.WARNING, logger="presidio-analyzer"), caplog.at_level(
        logging.DEBUG
    ):
        # presidio-analyzer at DEBUG logs a context list rebuilt from the raw
        # prompt (third-party, triggered by detect_pii alone); scope it out.
        apply_anonymization(PROMPT_WITH_PII, None)
    assert "jane@company.org" not in caplog.text
    assert "415-555-0123" not in caplog.text


def test_clean_prompt_is_unchanged_with_empty_report_and_mapping():
    assert apply_anonymization(CLEAN_PROMPT, None) == {
        "sanitized": CLEAN_PROMPT,
        "report": [],
        "mapping": {},
    }
