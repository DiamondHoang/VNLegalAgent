from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Tokenizer

DEFAULT_MAX_LENGTH = 512


def load_session_and_tokenizer(
    model_dir: Path, model_file: str, max_length: int
) -> tuple[ort.InferenceSession, Tokenizer]:
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=max_length)
    session = ort.InferenceSession(str(model_dir / model_file), providers=["CPUExecutionProvider"])
    return session, tokenizer


def encode_batch(tokenizer: Tokenizer, texts: list[str]) -> dict[str, NDArray[np.int64]]:
    enc = tokenizer.encode_batch(texts)
    width = max(len(e.ids) for e in enc)
    pad = tokenizer.token_to_id("<pad>") or 0
    ids = np.full((len(enc), width), pad, dtype=np.int64)
    mask = np.zeros((len(enc), width), dtype=np.int64)
    for i, e in enumerate(enc):
        ids[i, : len(e.ids)] = e.ids
        mask[i, : len(e.ids)] = 1
    return {"input_ids": ids, "attention_mask": mask}


class OnnxEmbedder:
    """Cài `Embedder`. Truy vấn và văn bản dùng cùng mô hình, CLS pooling, L2 (design.tex)."""

    dimensions = 1024

    def __init__(
        self,
        model_dir: Path,
        *,
        model_file: str = "onnx/model_int8.onnx",
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = 8,
    ) -> None:
        self._session, self._tokenizer = load_session_and_tokenizer(
            model_dir, model_file, max_length
        )
        self._batch_size = batch_size

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            feed = encode_batch(self._tokenizer, texts[start : start + self._batch_size])
            hidden = self._session.run(None, feed)[0]
            cls = hidden[:, 0, :].astype(np.float32)
            norms = np.linalg.norm(cls, axis=1, keepdims=True)
            if not np.all(np.isfinite(norms)) or np.any(norms == 0):
                raise ValueError("chuẩn hóa embedding thất bại")
            out.extend((cls / norms).tolist())
        return out

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_sync, texts)
