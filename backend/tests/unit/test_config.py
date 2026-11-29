"""Cấu hình tập trung và giới hạn ngân sách (T006)."""

from pathlib import Path

import pytest

from vnlegalagent.config import Limits, Settings


def test_default_limits_match_design() -> None:
    limits = Limits()
    assert limits.requests_per_minute == 24
    assert limits.input_tokens_per_minute == 16_000
    assert limits.max_llm_requests_per_query == 10
    assert limits.max_input_tokens == 32_000
    assert limits.max_input_tokens_long == 32_000
    assert limits.max_output_tokens == 512
    assert limits.run_deadline_seconds == 90
    assert limits.max_relationship_depth == 3
    assert limits.max_documents == 50
    assert limits.max_tool_calls == 100


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    assert "db.local" in settings.postgres_dsn
    assert settings.llm_api_key.get_secret_value() == "key"
    assert settings.llm_model == "m"
    assert "s3cret" not in repr(settings)


def test_missing_provider_variables_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY")
    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        Settings(_env_file=None)


def test_qdrant_collection_is_a_code_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).qdrant_collection == "document_chunks_full_v2"


def test_limits_must_be_positive() -> None:
    with pytest.raises(ValueError):
        Limits(requests_per_minute=0)


def test_relationship_depth_environment_reaches_runtime_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEGAL_RELATIONSHIP_RETRIEVAL_MAX_DEPTH", "7")
    monkeypatch.setenv("LEGAL_RELATIONSHIP_RETRIEVAL_TEST_DEPTHS", "[1,3,7]")
    settings = Settings(_env_file=None)
    assert settings.limits.max_relationship_depth == 7
    assert settings.legal_relationship_retrieval_test_depths == (1, 3, 7)


@pytest.mark.parametrize("depths", ["[]", "[1,1]", "[0,2]", "[-1]"])
def test_relationship_test_depths_reject_invalid_values(
    monkeypatch: pytest.MonkeyPatch, depths: str
) -> None:
    monkeypatch.setenv("LEGAL_RELATIONSHIP_RETRIEVAL_TEST_DEPTHS", depths)
    with pytest.raises(ValueError):
        Settings(_env_file=None)
