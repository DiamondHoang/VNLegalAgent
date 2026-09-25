"""Create chunk embeddings with CUDA or CPU and support resuming after interruption.

Run with automatic GPU selection, falling back to CPU:

    .\\.venv\\Scripts\\python.exe .\\processing\\embed_document_chunks.py

Force CPU execution:

    .\\.venv\\Scripts\\python.exe .\\processing\\embed_document_chunks.py --device cpu

The input is the JSON array from ``chunk_documents.py``. JSONL output is written in
batches so checkpoints can resume without rewriting the entire large file.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import tempfile
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from FlagEmbedding import BGEM3FlagModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "processed" / "document_chunks.json"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "document_chunk_embeddings.jsonl"
DEFAULT_CHECKPOINT = ROOT / "data" / "processed" / "document_chunk_embeddings.checkpoint.json"
DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_MAX_INPUT_CHARS = 12_000


def iter_json_array(path: Path, read_size: int = 1 << 20) -> Iterator[dict[str, Any]]:
    """Yield objects from a JSON array without loading the entire file into RAM."""
    decoder = json.JSONDecoder()
    buffer = ""
    started = False
    finished = False
    with path.open("r", encoding="utf-8") as stream:
        while not finished:
            chunk = stream.read(read_size)
            if not chunk and not buffer:
                break
            buffer += chunk
            while buffer:
                offset = 0
                while offset < len(buffer) and buffer[offset].isspace():
                    offset += 1
                if not started:
                    if offset == len(buffer):
                        buffer = ""
                        break
                    if buffer[offset] != "[":
                        raise ValueError(f"Cần một mảng JSON trong {path}")
                    started = True
                    buffer = buffer[offset + 1:]
                    continue
                if offset < len(buffer) and buffer[offset] == ",":
                    offset += 1
                    while offset < len(buffer) and buffer[offset].isspace():
                        offset += 1
                if offset == len(buffer):
                    buffer = ""
                    break
                if buffer[offset] == "]":
                    finished = True
                    buffer = ""
                    break
                try:
                    value, end = decoder.raw_decode(buffer, offset)
                except json.JSONDecodeError:
                    # The next object is split across two file reads.
                    buffer = buffer[offset:]
                    break
                if not isinstance(value, dict):
                    raise ValueError("Mỗi chunk văn bản phải là một object JSON")
                yield value
                buffer = buffer[end:]
            if not chunk:
                if not finished:
                    raise ValueError(f"Mảng JSON trong {path} chưa hoàn chỉnh")
                break


def write_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temp_path = Path(stream.name)
    os.replace(temp_path, path)


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Đã yêu cầu CUDA nhưng PyTorch không truy cập được GPU CUDA")
    return requested


def load_model(model_name: str, device: str):
    return BGEM3FlagModel(
        model_name,
        use_fp16=device.startswith("cuda"),
        devices=device,
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda hoặc cuda:0")
    parser.add_argument("--batch-size", type=int, help="Mặc định: CUDA 16, CPU 4.")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument(
        "--max-input-chars",
        type=int,
        default=DEFAULT_MAX_INPUT_CHARS,
        help=(
            "Reject an oversized source chunk before tokenization instead of "
            "silently truncating it (default: 12000)."
        ),
    )
    parser.add_argument("--limit", type=int, help="Chỉ embedding số chunks nguồn này (để thử nghiệm).")
    parser.add_argument("--restart", action="store_true", help="Bỏ output/checkpoint cũ và chạy lại từ đầu.")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    device = resolve_device(args.device)
    batch_size = args.batch_size or (16 if device.startswith("cuda") else 16)
    if batch_size < 1 or args.max_length < 1 or args.max_input_chars < 1:
        raise ValueError("batch size, max length và max input chars phải lớn hơn 0")

    if args.restart:
        for path in (args.output, args.checkpoint):
            if path.exists():
                path.unlink()
    checkpoint = load_checkpoint(args.checkpoint)
    completed = 0
    output_records = 0
    if checkpoint:
        if checkpoint.get("input") != str(args.input.resolve()):
            raise ValueError("Checkpoint thuộc input khác; hãy dùng --restart")
        if checkpoint.get("model") != args.model:
            raise ValueError("Checkpoint thuộc model khác; hãy dùng --restart")
        completed = int(checkpoint.get("completed_source_chunks", 0))
        output_records = int(checkpoint.get("output_records", completed))
        if not args.output.exists():
            raise FileNotFoundError("Có checkpoint nhưng thiếu output embedding; hãy dùng --restart")
    elif args.output.exists():
        raise FileExistsError(f"{args.output} đã tồn tại nhưng không có checkpoint; hãy dùng --restart")

    print(f"device={device}")
    print(f"model={args.model}")
    print(f"batch_size={batch_size}")
    print(f"resume_from={completed:,}")
    model = load_model(args.model, device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if completed else "w"
    source = iter_json_array(args.input)
    source = itertools.islice(source, completed, None)
    if args.limit is not None:
        source = itertools.islice(source, args.limit)

    def persist_checkpoint() -> None:
        write_checkpoint(args.checkpoint, {
            "input": str(args.input.resolve()),
            "output": str(args.output.resolve()),
            "model": args.model,
            "device": device,
            "max_length": args.max_length,
            "completed_source_chunks": completed,
            "output_records": output_records,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    with args.output.open(mode, encoding="utf-8", newline="\n") as stream:
        while True:
            batch = list(itertools.islice(source, batch_size))
            if not batch:
                break
            texts = [str(row["content_text"]) for row in batch]
            oversized_chars = [
                (str(row.get("chunk_id")), len(text))
                for row, text in zip(batch, texts, strict=True)
                if len(text) > args.max_input_chars
            ]
            if oversized_chars:
                chunk_id, size = oversized_chars[0]
                raise ValueError(
                    f"Chunk {chunk_id} has {size:,} characters, exceeding "
                    f"--max-input-chars={args.max_input_chars:,}; regenerate chunks"
                )

            tokenized = model.tokenizer(
                texts,
                add_special_tokens=True,
                truncation=False,
                return_length=True,
            )
            token_lengths = tokenized["length"]
            oversized_tokens = [
                (str(row.get("chunk_id")), int(length))
                for row, length in zip(batch, token_lengths, strict=True)
                if int(length) > args.max_length
            ]
            if oversized_tokens:
                chunk_id, size = oversized_tokens[0]
                raise ValueError(
                    f"Chunk {chunk_id} has {size:,} tokens, exceeding "
                    f"--max-length={args.max_length:,}; lower --max-chars when chunking"
                )

            result = model.encode(
                texts,
                batch_size=len(texts),
                max_length=args.max_length,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            vectors = result["dense_vecs"]
            if len(vectors) != len(batch):
                raise RuntimeError("Model trả về số embedding không khớp với số input")
            for row, vector in zip(batch, vectors, strict=True):
                json.dump({
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "embedding": vector.tolist(),
                }, stream, ensure_ascii=False, separators=(",", ":"))
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            completed += len(batch)
            output_records += len(batch)
            persist_checkpoint()
            print(f"embedded={completed:,}", flush=True)

    persist_checkpoint()
    print(f"output={args.output.resolve()}")
    print(f"checkpoint={args.checkpoint.resolve()}")


if __name__ == "__main__":
    main()
