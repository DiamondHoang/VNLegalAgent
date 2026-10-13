"""Cross-encoder chấm lại cặp (câu hỏi, điều khoản) — thành viên A.

Bi-encoder nhúng câu hỏi và điều khoản riêng rẽ rồi so hai vector, nên vector
của một chunk đã cố định từ trước khi có câu hỏi nào. Cross-encoder đọc cả cặp
cùng lúc và cân được từng chữ của câu hỏi với điều khoản. Nó quá chậm cho
672.614 chunk, nên chỉ bao giờ nhìn thấy danh sách ngắn mà bi-encoder đã lọc.

Mọi tham số ở đây phải trùng với ``experiments/hierarchy_prefix/rerank.py``,
vì con số đã đo (R@1 0,376 -> 0,450, net +4.792 trên 1.000 câu) là đo với
đúng những tham số đó:

* model ``BAAI/bge-reranker-v2-m3``
* ``max_length=1024``
* ``use_fp16`` trên CUDA
* text đưa vào là bản V2 — tiền tố phân cấp dựng tại lúc truy vấn

``FlagEmbedding`` chặn luồng, nên việc chấm chạy ở worker thread.
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from . import model_registry

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LENGTH = 1024
DEFAULT_BATCH_SIZE = 32


class CrossEncoderReranker:
    """Chấm điểm từng cặp (câu hỏi, text điều khoản)."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._max_length = max_length
        self._batch_size = batch_size

    async def score_pairs(self, pairs: Sequence[Sequence[str]]) -> list[float]:
        """Điểm cho từng cặp, cùng thứ tự với đầu vào.

        Trả về danh sách rỗng khi đầu vào rỗng, để người gọi không phải bọc
        thêm một nhánh if nữa quanh mỗi lần dùng.
        """
        if not pairs:
            return []
        model = await model_registry.get_model(self._model_name, self._device)
        return await asyncio.to_thread(self._score, model, pairs)

    def _score(self, model: Any, pairs: Sequence[Sequence[str]]) -> list[float]:
        scores = model.compute_score(
            [list(pair) for pair in pairs],
            batch_size=self._batch_size,
            max_length=self._max_length,
        )
        # compute_score trả về MỘT số float khi chỉ có một cặp, không phải
        # danh sách một phần tử. Không bọc lại thì người gọi lặp qua một float
        # và vỡ — hoặc tệ hơn, lặp qua các chữ số nếu ai đó ép sang chuỗi.
        if not isinstance(scores, list):
            return [float(scores)]
        return [float(score) for score in scores]


class FixtureReranker:
    """Trả điểm dựng sẵn, không nạp torch. Dùng cho unit test.

    Cài cùng giao diện với bản thật — đó mới là điểm: thay vào thì không có
    gì phía trên phải đổi.
    """

    def __init__(self, scores: dict[str, float], default: float = 0.0) -> None:
        self._scores = scores
        self._default = default

    async def score_pairs(self, pairs: Sequence[Sequence[str]]) -> list[float]:
        return [self._scores.get(pair[1], self._default) for pair in pairs]


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_MODEL",
    "CrossEncoderReranker",
    "FixtureReranker",
]
