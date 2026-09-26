"""Load BGE-M3 once per process (member A).

``BGEM3FlagModel`` pulls roughly 2.2 GB of weights plus torch into the
process. Two concurrent first requests would otherwise load it twice, so the
load is guarded by an :class:`asyncio.Lock` and cached.

``FlagEmbedding`` is imported inside the loader, never at module scope: unit
tests import this module to assert the caching behaviour and must not drag
torch in.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

_lock = asyncio.Lock()
_models: dict[tuple[str, str], Any] = {}


def _default_device() -> str:
    """Pick cuda when available, else cpu, without importing torch eagerly."""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load(model_name: str, device: str) -> Any:
    """Instantiate the model exactly as the corpus was embedded.

    ``use_fp16`` follows ``processing/embed_document_chunks.py``: half
    precision on CUDA, full precision on CPU.
    """
    from FlagEmbedding import BGEM3FlagModel

    return BGEM3FlagModel(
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
    """Return the cached model, loading it under a lock on first use.

    ``loader`` exists so tests can substitute a stub and verify that
    concurrent callers trigger exactly one load.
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
    """Load the model ahead of the first request.

    Without this the first query pays the full load time, which on CPU is
    tens of seconds and looks like a hung request.
    """
    await get_model(model_name, device, loader=loader)


def clear() -> None:
    """Drop the cache. For tests only."""
    _models.clear()


def loaded_keys() -> list[tuple[str, str]]:
    """Currently cached ``(model_name, device)`` pairs. For tests only."""
    return sorted(_models)


__all__ = ["clear", "get_model", "loaded_keys", "warmup"]
