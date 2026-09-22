"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
import os


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Provider-neutral settings shared by every LLM-backed agent."""

    provider: str
    base_url: str
    model: str
    api_key: str | None = None

    @classmethod
    def from_env(cls) -> "LLMSettings":
        api_key = os.getenv("LLM_API_KEY") or None
        return cls(
            provider=os.getenv("LLM_PROVIDER", "ollama"),
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434"),
            model=os.getenv("LLM_MODEL", "gemma4:31b-cloud"),
            api_key=api_key,
        )


@dataclass(frozen=True, slots=True)
class Settings:
    llm: LLMSettings

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(llm=LLMSettings.from_env())
