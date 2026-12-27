"""Môi trường chạy của API: kho, mô hình và dựng `Deps` cho từng lượt."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from vnlegalagent.agents.hybrid_retrieval import HybridConfig
from vnlegalagent.agents.query_planning.planner import SystemClock
from vnlegalagent.config import REPO_ROOT, Settings
from vnlegalagent.health import HealthProbe
from vnlegalagent.orchestration.deps import Deps
from vnlegalagent.ports import RunStore


class Runtime(Protocol):
    runs: RunStore

    def new_deps(self) -> Deps: ...

    def probes(self) -> Mapping[str, HealthProbe]: ...

    async def close(self) -> None: ...


class ProductionRuntime:
    """Kho thật (Postgres, Qdrant, Neo4j), mô hình ONNX và NVIDIA LLM; Deps mới cho mỗi lượt."""

    def __init__(self, settings: Settings) -> None:
        from neo4j import AsyncGraphDatabase
        from qdrant_client import AsyncQdrantClient

        from vnlegalagent.infrastructure.embedding import OnnxEmbedder
        from vnlegalagent.infrastructure.llm import build_rate_limiter
        from vnlegalagent.infrastructure.neo4j import Neo4jStore
        from vnlegalagent.infrastructure.probes import build_probes
        from vnlegalagent.infrastructure.qdrant import QdrantStore
        from vnlegalagent.infrastructure.reranker import OnnxReranker

        self._settings = settings
        self._probes = build_probes(settings)
        self._driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        )
        self._graph = Neo4jStore(self._driver)
        self._qdrant = QdrantStore(
            AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False),
            collection=settings.qdrant_collection,
        )
        if settings.embedding_model_dir is None or settings.reranker_model_dir is None:
            raise ValueError("Set EMBEDDING_MODEL_DIR and RERANKER_MODEL_DIR in .env")
        self._embedder = OnnxEmbedder(settings.embedding_model_dir)
        reranker_file = settings.reranker_model_dir / "onnx" / "model_int8.onnx"
        self._reranker = (
            OnnxReranker(settings.reranker_model_dir)
            if settings.rerank_enabled and reranker_file.exists()
            else None
        )
        from vnlegalagent.infrastructure.lexical import Bm25LexicalStore

        bm25_dir = settings.bm25_index_dir or Path("data/bm25")
        self._lexical = Bm25LexicalStore(
            str(bm25_dir if bm25_dir.is_absolute() else REPO_ROOT / bm25_dir)
        )
        if not self._lexical.available():
            raise ValueError(
                f"Chưa có chỉ mục BM25 ở {bm25_dir}: chạy `python scripts/load_all.py`"
            )
        self._limiter = build_rate_limiter(settings.limits, settings)
        self._pool: Any = None
        self._pg: Any = None
        self.runs: RunStore = None  # type: ignore[assignment]  # gán trong open()

    @property
    def limiter(self) -> Any:
        """Bộ hạn mức RPM dùng chung cho mọi lần gọi LLM (kể cả agent gọi tool)."""
        return self._limiter

    async def open(self) -> None:
        from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool, migrate

        self._pool = await create_pool(self._settings.postgres_dsn)
        await migrate(self._pool)
        self._pg = PostgresStore(self._pool)
        self.runs = self._pg

    def new_deps(self) -> Deps:
        from vnlegalagent.infrastructure.llm import build_llm_client

        assert self._pg is not None
        return Deps(
            documents=self._pg,
            semantic=self._qdrant,
            relationships=self._graph,
            embedder=self._embedder,
            reranker=self._reranker,
            llm=build_llm_client(self._settings, self._limiter),
            runs=self._pg,
            limits=self._settings.limits,
            hybrid=HybridConfig(
                use_rerank=self._reranker is not None,
                rerank_pool=self._settings.hybrid_retrieval_rerank_top_k,
            ),
            clock=SystemClock(),
            now=lambda: datetime.now(UTC),
            lexical=self._lexical,
            prompt_variants={"planner": self._settings.query_planning_prompt},
        )

    def probes(self) -> Mapping[str, HealthProbe]:
        return self._probes

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
        await self._driver.close()
