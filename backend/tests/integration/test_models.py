"""Mô hình ONNX thật (embedding + reranker); bỏ qua nếu chưa tải mô hình (T015)."""

from __future__ import annotations

import math

import pytest

from vnlegalagent.config import REPO_ROOT
from vnlegalagent.infrastructure.embedding import OnnxEmbedder
from vnlegalagent.infrastructure.reranker import OnnxReranker

pytestmark = pytest.mark.integration

EMB_DIR = REPO_ROOT / "data" / "models" / "bge-m3-smoke"
RR_DIR = REPO_ROOT / "data" / "models" / "bge-reranker-v2-m3"


@pytest.mark.skipif(not (EMB_DIR / "onnx" / "model_int8.onnx").exists(), reason="thiếu mô hình")
async def test_embedding_is_1024d_unit_norm_and_semantic() -> None:
    emb = OnnxEmbedder(EMB_DIR)
    vecs = await emb.embed(
        ["Thời hạn thử việc tối đa là bao lâu?", "Thử việc không quá 60 ngày", "Mức thuế suất VAT"]
    )
    assert len(vecs) == 3 and all(len(v) == 1024 for v in vecs)
    assert all(abs(math.sqrt(sum(x * x for x in v)) - 1) < 1e-3 for v in vecs)

    def cos(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert cos(vecs[0], vecs[1]) > cos(vecs[0], vecs[2])
    assert await emb.embed([]) == []


@pytest.mark.skipif(not (RR_DIR / "onnx" / "model_int8.onnx").exists(), reason="thiếu mô hình")
async def test_reranker_scores_relevant_passage_higher_and_keeps_order() -> None:
    rr = OnnxReranker(RR_DIR)
    scores = await rr.rerank(
        "Thời gian thử việc tối đa bao nhiêu ngày?",
        ["Thuế giá trị gia tăng có mức 10%.", "Thời gian thử việc không quá 60 ngày."],
    )
    assert len(scores) == 2 and scores[1] > scores[0]
    assert await rr.rerank("q", []) == []
