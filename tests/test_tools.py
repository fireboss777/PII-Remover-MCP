from pii_remover.tools import Candidate, _nlp_configuration, detect_pii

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
    assert _nlp_configuration() == {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }


def test_nlp_config_honors_spacy_model_env_override(monkeypatch):
    monkeypatch.setenv("SPACY_MODEL", "en_core_web_md")
    assert _nlp_configuration()["models"][0]["model_name"] == "en_core_web_md"
