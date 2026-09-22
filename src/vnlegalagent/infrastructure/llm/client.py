"""Provider-neutral LLM client construction."""

from vnlegalagent.config import LLMSettings


def create_llm_client(settings: LLMSettings) -> object:
    """Create the configured SDK client without exposing it to application agents."""

    raise NotImplementedError(
        f"Member C: create the client for LLM provider {settings.provider!r}"
    )
