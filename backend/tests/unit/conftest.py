"""Unit test không đọc .env thật: dựng biến môi trường tối thiểu cho `Settings` (LLM NVIDIA + kết nối giả)."""

import pytest

BASE_ENV = {
    "NVIDIA_API_KEY": "key",
    "NVIDIA_MODEL": "m",
    "NVIDIA_BASE_URL": "http://llm.local/v1",
    "NVIDIA_TIMEOUT_SECONDS": "90",
    "NVIDIA_MAX_ATTEMPTS": "3",
    "NVIDIA_RETRY_INITIAL_SECONDS": "1",
    "NVIDIA_RETRY_MAX_SECONDS": "2",
    "NVIDIA_RETRY_JITTER_SECONDS": "0",
    "NVIDIA_REQUESTS_PER_MINUTE": "30",
    "NVIDIA_AGENT_TIMEOUT_SECONDS": "90",
    "NVIDIA_AGENT_MAX_RETRIES": "8",
    "POSTGRES_HOST": "db.local",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USER": "u",
    "POSTGRES_PASSWORD": "s3cret",
    "POSTGRES_DB": "d",
    "QDRANT_URL": "http://q:6333",
    "NEO4J_URI": "bolt://n:7687",
    "NEO4J_USER": "neo4j",
    "NEO4J_PASSWORD": "pw",
}


@pytest.fixture(autouse=True)
def _base_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in BASE_ENV.items():
        monkeypatch.setenv(k, v)
