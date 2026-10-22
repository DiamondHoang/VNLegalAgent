"""Nhúng chunk kèm vị trí phân cấp (V2). Bản sửa của embed_document_chunks.py.

KHÔNG ghi đè file gốc — đây là file thứ hai, chạy song song với nó. Tự chứa,
chỉ cần copy MỘT file này vào processing/ là chạy được::

    .\\.venv\\Scripts\\python.exe .\\processing\\embed_document_chunks_v2.py

===========================================================================
KHÁC BẢN GỐC CHỖ NÀO
===========================================================================

(1) CHỨC NĂNG — đúng một dòng.

        gốc:  texts = [str(row["content_text"]) for row in batch]
        mới:  texts = [render_v2(row["hierarchy_path"], content) ...]

    Ví dụ thật, chunk 185666_000006 của Nghị định 336/2025/NĐ-CP::

        gốc:  "Đơn vị sự nghiệp công lập;"
        mới:  "Chương I. NHỮNG QUY ĐỊNH CHUNG › Điều 2. Đối tượng bị xử phạt
               › Khoản 2 › Điểm b\\nĐơn vị sự nghiệp công lập;"

    Chuỗi "Đơn vị sự nghiệp công lập;" xuất hiện ở 18 chunk thuộc 16 văn bản
    khác nhau. Nhúng riêng content thì 18 vector trùng nhau tới 4 chữ số thập
    phân — không cách nào xếp hạng đúng cái cần tìm. Đo trên toàn kho:
    135.533/672.614 chunk (20,2%) có nội dung trùng khít một chunk khác.

    Mọi thứ còn lại trong file này tồn tại chỉ để dòng đó không âm thầm làm
    hỏng dữ liệu.

(2) AN TOÀN — checkpoint ghi variant, và từ chối resume checkpoint của bản gốc.

    Bản gốc chỉ so khớp ``input`` và ``model``. Nếu lỡ resume một lần chạy V0
    bằng script này, phần đầu file là V0 và phần sau là V2: file hợp lệ, không
    lỗi, không cảnh báo, và index sinh ra trộn hai không gian vector — gần như
    không chẩn đoán được về sau. Checkpoint của bản gốc không có khoá
    ``variant`` nên sẽ bị từ chối ngay.

(3) AN TOÀN — output tách riêng: document_chunk_embeddings.V2.jsonl.
    Không bao giờ ghi đè hay append vào file embedding cũ.

(4) AN TOÀN — prefix quá dài không được giết cả lần chạy.

    Đo trên 672.614 chunk thật: prefix dài trung bình +118 ký tự (+16,2%),
    dài nhất 2.826 ký tự. Một chunk sát trần 8.192 token khi cộng prefix sẽ
    vượt trần, và bản gốc raise ValueError -> chết giữa chừng sau nhiều giờ
    GPU. Cắt content thì sai, vì khi đó V2 và V0 không còn cùng nội dung để so.
    Nên ở đây: bỏ dần các tầng NGOÀI CÙNG của prefix (Chương, rồi Mục...) cho
    tới khi vừa, giữ nguyên content. Tầng trong (Điều/Khoản/Điểm kèm tiêu đề)
    là phần định danh được chunk; tiêu đề Chương mới là phần khuôn mẫu
    ("NHỮNG QUY ĐỊNH CHUNG" có ở hàng nghìn văn bản). Số lần cắt được đếm và
    in ra cuối run — im lặng là không chấp nhận được.

(5) MINH BẠCH — in thống kê prefix khi chạy xong.

===========================================================================
KHÔNG đổi, và đây là chủ ý
===========================================================================

* Phía TRUY VẤN vẫn nhúng câu hỏi trần, không prefix. BGE-M3 đối xứng, không
  dùng instruction prefix, và thí nghiệm V2 đã đo đúng theo cách này (corpus
  có prefix, query không). Thêm prefix vào query sẽ cho kết quả khác con số
  đã đo. Đừng "sửa" chỗ này.
* Model, max_length=8192, return_sparse=False, return_colbert_vecs=False,
  use_fp16 theo device — giữ nguyên để V2 chỉ khác V0 đúng ở phần text.

===========================================================================
SAU KHI CHẠY XONG
===========================================================================

Nạp vào MỘT COLLECTION QDRANT KHÁC. import_embeddings.py đọc hết từ biến môi
trường nên không phải sửa file nào::

    QDRANT_EMBEDDINGS_FILE=/data/processed/document_chunk_embeddings.V2.jsonl
    QDRANT_COLLECTION=document_chunks_v2

CHUNK_NAMESPACE giữ nguyên nên qdrant_id không đổi, join sang PostgreSQL vẫn
chạy. content_text trong PostgreSQL KHÔNG đổi: prefix chỉ tồn tại trong vector,
nguyên văn trả cho người dùng vẫn là nguyên văn.

===========================================================================
CẢNH BÁO có sẵn từ trước, không do thay đổi này gây ra
===========================================================================

1.837 chunk có content_text > 30.000 ký tự, dài nhất 12.647.010 ký tự. Chúng
vượt --max-input-chars NGAY CẢ Ở V0 (prefix không đẩy thêm chunk nào qua
ngưỡng). Một lần chạy lại, V0 hay V2, đều sẽ dừng ở chunk đầu tiên trong số
đó. Phải xử lý trước: sửa khâu chunking, hoặc nâng --max-input-chars. Một
chunk 12,6 triệu ký tự là lỗi chunking, không phải chuyện của embedding.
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
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "document_chunk_embeddings.V2.jsonl"
DEFAULT_CHECKPOINT = ROOT / "data" / "processed" / "document_chunk_embeddings.V2.checkpoint.json"
DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_MAX_INPUT_CHARS = 30_000

#: Ghi vào checkpoint. Chỉ để chặn việc resume nhầm một lần chạy V0.
VARIANT = "V2"


# ---------------------------------------------------------------------------
# Dựng text đưa vào mô hình
#
# Giữ đúng từng ký tự như experiments/hierarchy_prefix/variants.py đã dùng khi
# đo. Đã đối chiếu trên cả 672.614 chunk thật: không lệch chunk nào. Sửa bất kỳ
# hằng số nào dưới đây là text nhúng khác text đã đo, và sai lệch đó sẽ không
# báo lỗi ở đâu cả — nó chỉ hiện ra dưới dạng một bảng kết quả trông hợp lý.
# ---------------------------------------------------------------------------

#: Thứ tự lồng nhau trong hierarchy_path. Soi gương LEVEL_KEYS ở
#: src/vnlegalagent/infrastructure/postgres/hierarchy.py.
LEVEL_KEYS: tuple[str, ...] = ("chương", "mục", "tiểu_mục", "điều", "khoản", "điểm")
LABEL_KEY = "nhãn"
TITLE_KEY = "tiêu_đề"

#: Ngăn cách giữa các tầng. Ký tự không xuất hiện trong kho văn bản, nên prefix
#: luôn tách lại được để kiểm tra.
LEVEL_SEPARATOR = " › "

#: Ngăn cách giữa toàn bộ prefix và phần nội dung điều khoản.
PREFIX_SEPARATOR = "\n"


def walk_levels(hierarchy_path: Any) -> list[tuple[str, str | None]]:
    """Trả về ``(nhãn, tiêu_đề)`` từ tầng ngoài cùng vào trong.

    Dữ liệu thật không gốc hoá nhất quán — 369.588 chunk bắt đầu từ ``chương``
    còn 239.265 chunk bắt đầu thẳng từ ``điều`` không có chương nào ở trên —
    nên hàm này đi theo khoá nào thật sự có mặt, không giả định độ sâu cố định.
    """
    levels: list[tuple[str, str | None]] = []
    node = hierarchy_path
    while isinstance(node, dict):
        label = node.get(LABEL_KEY)
        title = node.get(TITLE_KEY)
        if isinstance(label, str) and label.strip():
            title_text = title.strip() if isinstance(title, str) and title.strip() else None
            levels.append((label.strip(), title_text))
        next_node = None
        for key in LEVEL_KEYS:
            candidate = node.get(key)
            if isinstance(candidate, dict):
                next_node = candidate
                break
        if next_node is None:
            break
        node = next_node
    return levels


def render_v2(hierarchy_path: Any, content_text: str) -> str:
    """Nhãn kèm tiêu đề của từng tầng, rồi xuống dòng, rồi nội dung điều khoản.

    Chunk có ``hierarchy_path`` rỗng thì trả về đúng content. Đó không phải
    lỗi: 62.982 chunk (9,4%) thật sự không có vị trí nào.
    """
    content = content_text or ""
    levels = walk_levels(hierarchy_path)
    if not levels:
        return content
    prefix = LEVEL_SEPARATOR.join(
        f"{label}. {title}" if title else label for label, title in levels
    )
    if not prefix:
        return content
    return f"{prefix}{PREFIX_SEPARATOR}{content}"


def drop_outermost_level(hierarchy_path: Any) -> Any:
    """Bỏ tầng ngoài cùng, trả về phần còn lại. Xem lý do (4) ở đầu file."""
    if not isinstance(hierarchy_path, dict):
        return None
    for key in LEVEL_KEYS:
        child = hierarchy_path.get(key)
        if isinstance(child, dict):
            return child
    return None


def render_within_budget(hierarchy_path: Any, content: str, *, fits) -> tuple[str, int]:
    """Dựng text, rồi rút ngắn prefix cho tới khi ``fits(text)`` đúng.

    Trả về ``(text, số_tầng_đã_bỏ)``. Content KHÔNG bao giờ bị cắt: nếu riêng
    content đã vượt trần thì trả về content trần và để guard phía ngoài báo
    lỗi — đó là lỗi của khâu chunking, và che nó đi sẽ làm V2 không còn so
    được với V0 trên cùng nội dung.
    """
    text = render_v2(hierarchy_path, content)
    if fits(text):
        return text, 0

    node = hierarchy_path
    dropped = 0
    while True:
        node = drop_outermost_level(node)
        dropped += 1
        if node is None:
            return content, dropped
        text = render_v2(node, content)
        if fits(text):
            return text, dropped


# ---------------------------------------------------------------------------
# Đọc, checkpoint, nhúng — nguyên từ bản gốc trừ các chỗ đã nêu ở đầu file
# ---------------------------------------------------------------------------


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
    return BGEM3FlagModel(model_name, use_fp16=device.startswith("cuda"), devices=device)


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
    parser.add_argument("--max-input-chars", type=int, default=DEFAULT_MAX_INPUT_CHARS)
    parser.add_argument("--limit", type=int, help="Chỉ embedding số chunks nguồn này (để thử nghiệm).")
    parser.add_argument("--restart", action="store_true", help="Bỏ output/checkpoint cũ và chạy lại từ đầu.")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    device = resolve_device(args.device)
    batch_size = args.batch_size or (16 if device.startswith("cuda") else 4)
    if batch_size < 1 or args.max_length < 1 or args.max_input_chars < 1:
        raise ValueError("batch size, max length và max input chars phải lớn hơn 0")

    if args.restart:
        for path in (args.output, args.checkpoint):
            if path.exists():
                path.unlink()

    checkpoint = load_checkpoint(args.checkpoint)
    completed = 0
    output_records = 0
    prefixed = 0
    trimmed = 0
    chars_v0 = 0
    chars_out = 0
    if checkpoint:
        if checkpoint.get("input") != str(args.input.resolve()):
            raise ValueError("Checkpoint thuộc input khác; hãy dùng --restart")
        if checkpoint.get("model") != args.model:
            raise ValueError("Checkpoint thuộc model khác; hãy dùng --restart")
        # Lý do (2). Checkpoint của bản gốc không có khoá này -> bị từ chối.
        if checkpoint.get("variant") != VARIANT:
            raise ValueError(
                f"Checkpoint không phải của {VARIANT} (variant="
                f"{checkpoint.get('variant')!r}). Resume sẽ trộn hai loại text "
                "vào cùng một file embedding. Dùng --restart, hoặc chạy tiếp "
                "bằng đúng script đã tạo ra checkpoint đó."
            )
        # Checkpoint hợp lệ nhưng ghép với output SAI thì hậu quả y hệt: nửa
        # file là text này, nửa kia là text khác, mà file vẫn đủ dòng và đủ
        # chunk_id nên không chỗ nào báo lỗi. Resume chỉ tin một con số đếm,
        # nó không bao giờ đọc lại output để kiểm. Nên phải chặn ở đây.
        if checkpoint.get("output") != str(args.output.resolve()):
            raise ValueError(
                f"Checkpoint thuộc output {checkpoint.get('output')!r}, đang ghi vào "
                f"{str(args.output.resolve())!r}. Resume sẽ nối tiếp vào một file "
                "được sinh ra từ text khác. Dùng --restart, hoặc sửa lại --output."
            )
        completed = int(checkpoint.get("completed_source_chunks", 0))
        output_records = int(checkpoint.get("output_records", completed))
        prefixed = int(checkpoint.get("chunks_with_prefix", 0))
        trimmed = int(checkpoint.get("chunks_prefix_trimmed", 0))
        chars_v0 = int(checkpoint.get("chars_content", 0))
        chars_out = int(checkpoint.get("chars_embedded", 0))
        if not args.output.exists():
            raise FileNotFoundError("Có checkpoint nhưng thiếu output embedding; hãy dùng --restart")
        # Kích thước file được chốt lại sau mỗi lần fsync, nên lệch kích thước
        # nghĩa là file đã bị ghi thêm hoặc cắt bớt bởi một tiến trình khác kể
        # từ lần ghi checkpoint cuối. Append tiếp lên đó là hỏng âm thầm.
        expected_bytes = checkpoint.get("output_bytes")
        actual_bytes = args.output.stat().st_size
        if expected_bytes is not None and int(expected_bytes) != actual_bytes:
            raise ValueError(
                f"Output có {actual_bytes:,} byte nhưng checkpoint ghi "
                f"{int(expected_bytes):,} byte — file đã bị thay đổi ngoài script "
                "này. Dùng --restart."
            )
    elif args.output.exists():
        raise FileExistsError(f"{args.output} đã tồn tại nhưng không có checkpoint; hãy dùng --restart")

    print(f"variant={VARIANT}")
    print(f"device={device}")
    print(f"model={args.model}")
    print(f"batch_size={batch_size}")
    print(f"output={args.output}")
    print(f"resume_from={completed:,}")
    model = load_model(args.model, device)

    def token_length(text: str) -> int:
        return int(
            model.tokenizer(
                text, add_special_tokens=True, truncation=False, return_length=True
            )["length"][0]
        )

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
            "variant": VARIANT,
            "device": device,
            "max_length": args.max_length,
            "completed_source_chunks": completed,
            "output_records": output_records,
            "chunks_with_prefix": prefixed,
            "chunks_prefix_trimmed": trimmed,
            "chars_content": chars_v0,
            "chars_embedded": chars_out,
            # Chốt sau fsync, dùng làm dấu niêm phong cho lần resume sau.
            "output_bytes": args.output.stat().st_size if args.output.exists() else 0,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    with args.output.open(mode, encoding="utf-8", newline="\n") as stream:
        while True:
            batch = list(itertools.islice(source, batch_size))
            if not batch:
                break

            contents = [str(row.get("content_text") or "") for row in batch]

            # Guard ký tự chạy trên CONTENT, không trên text đã prefix: một chunk
            # 12 triệu ký tự là lỗi chunking và phải báo đúng tên lỗi đó.
            oversized_chars = [
                (str(row.get("chunk_id")), len(content))
                for row, content in zip(batch, contents, strict=True)
                if len(content) > args.max_input_chars
            ]
            if oversized_chars:
                chunk_id, size = oversized_chars[0]
                raise ValueError(
                    f"Chunk {chunk_id} có {size:,} ký tự content_text, vượt "
                    f"--max-input-chars={args.max_input_chars:,}; đây là lỗi khâu "
                    "chunking chứ không phải prefix — sửa chunking rồi chạy lại"
                )

            # ---- CHỖ THAY ĐỔI DUY NHẤT VỀ CHỨC NĂNG ----
            texts = []
            for row, content in zip(batch, contents, strict=True):
                text, dropped = render_within_budget(
                    row.get("hierarchy_path"),
                    content,
                    fits=lambda t: token_length(t) <= args.max_length,
                )
                if dropped:
                    trimmed += 1
                if text != content:
                    prefixed += 1
                chars_v0 += len(content)
                chars_out += len(text)
                texts.append(text)
            # --------------------------------------------

            # Chỉ còn một cách vượt trần token: riêng content đã quá dài.
            lengths = model.tokenizer(
                texts, add_special_tokens=True, truncation=False, return_length=True
            )["length"]
            oversized_tokens = [
                (str(row.get("chunk_id")), int(length))
                for row, length in zip(batch, lengths, strict=True)
                if int(length) > args.max_length
            ]
            if oversized_tokens:
                chunk_id, size = oversized_tokens[0]
                raise ValueError(
                    f"Chunk {chunk_id} có {size:,} token dù đã bỏ hết prefix, vượt "
                    f"--max-length={args.max_length:,}; giảm --max-chars khi chunking"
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
    print(f"\nvariant={VARIANT}")
    print(f"output={args.output.resolve()}")
    print(f"checkpoint={args.checkpoint.resolve()}")
    if completed:
        print(f"chunk có prefix : {prefixed:,}/{completed:,} ({prefixed / completed:.1%})")
        print(f"chunk bị cắt bớt prefix vì quá trần token: {trimmed:,}")
        if chars_v0:
            print(
                f"ký tự đưa vào model: {chars_out:,} so với {chars_v0:,} nếu chỉ content "
                f"(+{(chars_out / chars_v0 - 1) * 100:.1f}%)"
            )


if __name__ == "__main__":
    main()
