from pii_remover.config import Settings


def test_defaults(monkeypatch):
    # ambient env must not leak into the default assertions
    for var in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "PII_MODEL", "SPACY_MODEL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.base_url == "http://localhost:11434/v1"
    assert s.api_key == "local"
    assert s.model == "llama3.1"
    assert s.spacy_model == "en_core_web_sm"


def test_env_override(monkeypatch):
    monkeypatch.setenv("PII_MODEL", "qwen2.5")
    assert Settings.from_env().model == "qwen2.5"
