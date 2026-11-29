from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from tokenizers import Tokenizer


class OnnxReranker:
    """Cài `Reranker`: điểm logit cho từng cặp (câu hỏi, đoạn), cùng thứ tự đầu vào."""

    def __init__(
        self,
        model_dir: Path,
        *,
        model_file: str = "onnx/model_int8.onnx",
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_length, strategy="only_second")
        self._session = ort.InferenceSession(
            str(model_dir / model_file), providers=["CPUExecutionProvider"]
        )
        self._batch_size = batch_size

    def _score_sync(self, query: str, passages: list[str]) -> list[float]:
        scores: list[float] = []
        pad = self._tokenizer.token_to_id("<pad>") or 0
        for start in range(0, len(passages), self._batch_size):
            enc = self._tokenizer.encode_batch(
                [(query, p) for p in passages[start : start + self._batch_size]]
            )
            width = max(len(e.ids) for e in enc)
            ids = np.full((len(enc), width), pad, dtype=np.int64)
            mask = np.zeros((len(enc), width), dtype=np.int64)
            for i, e in enumerate(enc):
                ids[i, : len(e.ids)] = e.ids
                mask[i, : len(e.ids)] = 1
            logits = self._session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            scores.extend(float(x) for x in logits.reshape(len(enc), -1)[:, 0])
        return scores

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(self._score_sync, query, passages)
