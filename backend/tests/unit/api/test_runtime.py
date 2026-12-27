"""`ProductionRuntime.new_deps` phải đưa lựa chọn trong `.env` tới workflow."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vnlegalagent.agents.query_planning.planner import PLANNER_PROMPTS
from vnlegalagent.api.runtime import ProductionRuntime
from vnlegalagent.config import Limits


@pytest.mark.parametrize("variant", list(PLANNER_PROMPTS))
def test_new_deps_uses_query_planning_prompt(variant: str) -> None:
    runtime = ProductionRuntime.__new__(ProductionRuntime)  # bỏ qua việc mở DB và nạp mô hình
    runtime._settings = SimpleNamespace(  # type: ignore[assignment]
        limits=Limits(), hybrid_retrieval_rerank_top_k=200, query_planning_prompt=variant
    )
    runtime._pg = runtime._qdrant = runtime._graph = runtime._embedder = object()  # type: ignore[assignment]
    runtime._reranker = runtime._lexical = runtime._limiter = None  # type: ignore[assignment]

    with patch("vnlegalagent.infrastructure.llm.build_llm_client"):
        deps = runtime.new_deps()

    assert deps.prompt_variants["planner"] == variant
