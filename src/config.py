"""Runtime settings loaded from environment variables."""

import os
from dataclasses import dataclass


@dataclass
class Settings:
    base_url: str
    api_key: str
    model: str
    spacy_model: str
    language: str
    score_threshold: float

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "local"),
            model=os.getenv("PII_MODEL", "llama3.1"),
            spacy_model=os.getenv("SPACY_MODEL", "en_core_web_sm"),
            language=os.getenv("PII_LANGUAGE", "en"),
            score_threshold=float(os.getenv("PII_SCORE_THRESHOLD", "0.3")),
        )
