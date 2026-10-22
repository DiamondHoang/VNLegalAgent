"""Nạp cross-encoder một lần cho mỗi tiến trình (thành viên A).

Cùng khuôn với ``infrastructure/embedding/model_registry.py`` và cùng một lý
do: ``FlagReranker`` kéo theo trọng số cộng với torch, hai request đầu tiên
chạy song song sẽ nạp hai lần. Khoá bằng :class:`asyncio.Lock` rồi cache lại.

``FlagEmbedding`` được import bên trong hàm nạp, không bao giờ ở mức module:
unit test import file này để kiểm hành vi cache và không được kéo torch vào.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

_lock = asyncio.Lock()
_models: dict[tuple[str, str], Any] = {}


def _default_device() -> str:
    """Chọn cuda nếu có, không thì cpu, mà không import torch sớm."""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _load(model_name: str, device: str) -> Any:
    """Dựng model đúng như lúc đo.

    ``use_fp16`` theo ``experiments/hierarchy_prefix/rerank.py``: nửa độ chính
    xác trên CUDA, đủ độ chính xác trên CPU.
    """
    from FlagEmbedding import FlagReranker

    return FlagReranker(
        model_name,
        use_fp16=device.startswith("cuda"),
        devices=device,
    )


async def get_model(
    model_name: str,
    device: str | None = None,
    *,
    loader: Callable[[str, str], Any] | None = None,
) -> Any:
    """Trả model đã cache, lần đầu thì nạp dưới khoá.

    ``loader`` để test thay bằng stub và kiểm rằng nhiều người gọi đồng thời
    chỉ kích hoạt đúng một lần nạp.
    """
    resolved_device = device or _default_device()
    key = (model_name, resolved_device)
    cached = _models.get(key)
    if cached is not None:
        return cached
    async with _lock:
        cached = _models.get(key)
        if cached is not None:
            return cached
        load = loader or _load
        model = await asyncio.to_thread(load, model_name, resolved_device)
        _models[key] = model
        return model


async def warmup(
    model_name: str,
    device: str | None = None,
    *,
    loader: Callable[[str, str], Any] | None = None,
) -> None:
    """Nạp trước khi có request đầu tiên.

    Không có nó thì câu hỏi đầu tiên gánh toàn bộ thời gian nạp, trên CPU là
    hàng chục giây và trông y như một request bị treo.
    """
    await get_model(model_name, device, loader=loader)


def clear() -> None:
    """Xoá cache. Chỉ dùng cho test."""
    _models.clear()


def loaded_keys() -> list[tuple[str, str]]:
    """Các cặp ``(model_name, device)`` đang cache. Chỉ dùng cho test."""
    return sorted(_models)


__all__ = ["clear", "get_model", "loaded_keys", "warmup"]
