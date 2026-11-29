"""Gán nhãn `expected_validity` (trạng thái hiệu lực của văn bản gốc tại ngày hỏi) cho 240 câu e2e.

Chạy:  .venv/Scripts/python.exe backend/scripts/experiments/label_validity.py
Cần Postgres và Neo4j đang chạy. Ghi thẳng vào trường `expected_validity` của `dataset/e2e/e2e_240.jsonl`
({<root_doc_id>: <trạng thái>}); các trường khác của dataset giữ nguyên. Chạy lại sẽ cho cùng kết quả (ghi đè nhãn cũ).
Lý do từng nhãn được in ra khi chạy (không lưu vào dataset vì schema `DatasetSample` không có chỗ cho lý do).

Nhãn được suy luận từ DỮ LIỆU GỐC (ngày hiệu lực/hết hiệu lực của văn bản trong Postgres, cạnh pháp lý trong Neo4j),
KHÔNG lấy từ đầu ra của Temporal Validity Engine hay của hệ thống nào, để chấm không bị vòng tròn. Quy tắc (theo thứ tự):
  1. ngày hỏi < ngày có hiệu lực của văn bản gốc            -> CHUA_CO_HIEU_LUC
  2. văn bản gốc có ngày hết hiệu lực <= ngày hỏi             -> HET_HIEU_LUC_TOAN_BO
  3. có cạnh sửa đổi/bổ sung/bãi bỏ/thay thế tác động lên văn bản gốc từ một văn bản tác động đã CÓ hiệu lực tại ngày hỏi
     (ngày có hiệu lực <= ngày hỏi, và chưa hết hiệu lực)     -> HET_HIEU_LUC_MOT_PHAN
  4. còn lại                                                  -> CON_HIEU_LUC
Ngày hiệu lực tính BAO GỒM ngày bắt đầu (ngày hỏi đúng bằng ngày có hiệu lực thì đã có hiệu lực).
Trường hợp quy tắc không kết luận chắc (thiếu ngày của văn bản tác động; bãi bỏ/thay thế đã có hiệu lực mà văn bản gốc chưa có ngày
hết hiệu lực) được đánh dấu `review` và xem xét riêng trong REVIEWED bên dưới.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "backend" / "src"))
DATASET = REPO / "dataset" / "e2e" / "e2e_240.jsonl"

import asyncpg  # noqa: E402
from neo4j import AsyncGraphDatabase  # noqa: E402

from vnlegalagent.agents.legal_relationship_retrieval import retrieve_relationships  # noqa: E402
from vnlegalagent.config import Settings  # noqa: E402
from vnlegalagent.contracts.agents import RelationshipRetrievalRequest  # noqa: E402
from vnlegalagent.contracts.relationships import LEGAL_EFFECT_RELATIONSHIPS  # noqa: E402
from vnlegalagent.infrastructure.neo4j import Neo4jStore  # noqa: E402

PARTIAL_TYPES = {"SUA_DOI_BO_SUNG", "BAI_BO", "THAY_THE"}

#: Kết quả duyệt thủ công các ca quy tắc đánh dấu `review` (đã đối chiếu dữ liệu gốc trong Postgres).
REVIEWED = {
    "e2e-240-071": "đã duyệt: 359/2025/NĐ-CP ban hành 2025-12-31, sau ngày hỏi 2025-07-01 nên chưa thể tác động; giữ CON_HIEU_LUC",
    "e2e-240-200": "đã duyệt: 01/2026/TT-BCT (hiệu lực 2026-01-17) chỉ bãi bỏ Điều 7 của 38/2025/TT-BCT, cùng các văn bản sửa đổi khác "
    "đã có hiệu lực; tác động một phần, không phải toàn bộ; giữ HET_HIEU_LUC_MOT_PHAN",
}


def flatten(nodes: list, depth: int, out: list[dict]) -> None:
    for n in nodes:
        m = n.metadata
        out.append(
            {
                "depth": depth,
                "rel": getattr(n.relationship, "value", str(n.relationship)),
                "doc": n.document_id,
                "so_ky_hieu": m.so_ky_hieu if m else None,
                "eff": str(m.ngay_co_hieu_luc) if m and m.ngay_co_hieu_luc else None,
                "end": str(m.ngay_het_hieu_luc) if m and m.ngay_het_hieu_luc else None,
            }
        )
        flatten(n.affected_by, depth + 1, out)


async def gather(roots: list[str]) -> tuple[dict, dict]:
    s = Settings()
    driver = AsyncGraphDatabase.driver(
        s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password.get_secret_value())
    )
    store = Neo4jStore(driver)
    conn = await asyncpg.connect(s.postgres_dsn)
    rows = await conn.fetch(
        'SELECT id::text id, so_ky_hieu, ngay_co_hieu_luc::text eff, ngay_het_hieu_luc::text "end", tinh_trang_hieu_luc::text snap '
        "FROM documents WHERE id::text = ANY($1::text[])",
        roots,
    )
    meta = {r["id"]: dict(r) for r in rows}
    edges: dict[str, list[dict]] = {}
    for i in range(0, len(roots), 20):
        res = await retrieve_relationships(
            RelationshipRetrievalRequest(
                document_ids=roots[i : i + 20],
                relationship_types=list(LEGAL_EFFECT_RELATIONSHIPS),
                max_depth=5,
            ),
            store,
            max_depth_limit=5,
            full_traversal=True,
        )
        for tree in res.relationships.documents:
            out: list[dict] = []
            flatten(tree.affected_by, 1, out)
            edges[tree.document_id] = out
    await conn.close()
    await driver.close()
    return meta, edges


def label(as_of: str, m: dict, edges: list[dict]) -> tuple[str, str, str | None]:
    """(trạng thái, lý do, cờ review)."""
    if m["eff"] and as_of < m["eff"]:
        return "CHUA_CO_HIEU_LUC", f"ngày hỏi {as_of} trước ngày có hiệu lực {m['eff']}", None
    if m["end"] and as_of >= m["end"]:
        return (
            "HET_HIEU_LUC_TOAN_BO",
            f"văn bản hết hiệu lực từ {m['end']} <= ngày hỏi {as_of}",
            None,
        )
    active, unknown = [], []
    for e in edges:
        if (
            e["rel"] not in PARTIAL_TYPES or e["depth"] != 1
        ):  # chỉ cạnh trực tiếp tác động lên văn bản gốc
            continue
        if e["eff"] is None:
            unknown.append(e)
        elif e["eff"] <= as_of and not (e["end"] and e["end"] <= as_of):
            active.append(e)
    if active:
        names = ", ".join(f"{e['so_ky_hieu']} ({e['rel']}, hiệu lực {e['eff']})" for e in active)
        review = None
        if any(e["rel"] in ("BAI_BO", "THAY_THE") for e in active):
            review = "có bãi bỏ/thay thế đã hiệu lực nhưng văn bản gốc chưa có ngày hết hiệu lực: xác nhận là một phần, không phải toàn bộ"
        return (
            "HET_HIEU_LUC_MOT_PHAN",
            f"bị tác động bởi văn bản đã có hiệu lực tại ngày hỏi: {names}",
            review,
        )
    if unknown:
        names = ", ".join(f"{e['so_ky_hieu']} ({e['rel']})" for e in unknown)
        return (
            "CON_HIEU_LUC",
            f"văn bản tác động thiếu ngày hiệu lực ({names}); coi là chưa tác động",
            "thiếu ngày hiệu lực của văn bản tác động",
        )
    later = [
        e
        for e in edges
        if e["depth"] == 1 and e["rel"] in PARTIAL_TYPES and e["eff"] and e["eff"] > as_of
    ]
    why = f"còn hiệu lực tại {as_of}" + (
        f"; các văn bản tác động ({', '.join(e['so_ky_hieu'] for e in later)}) chỉ có hiệu lực sau ngày hỏi"
        if later
        else ""
    )
    return "CON_HIEU_LUC", why, None


def main() -> None:
    cr, lf = chr(13), chr(10)
    raw = DATASET.read_bytes()
    crlf = (cr + lf).encode() in raw
    lines = [x for x in raw.decode("utf-8").replace(cr + lf, lf).split(lf) if x.strip()]
    cases = [json.loads(x) for x in lines]
    roots = sorted({r for c in cases for r in c["root_doc_ids"]})
    meta, edges = asyncio.run(gather(roots))
    from collections import Counter

    counts: Counter[str] = Counter()
    review_left = 0
    out_lines = []
    for c in cases:
        root = c["root_doc_id"] if "root_doc_id" in c else c["root_doc_ids"][0]
        status, why, review = label(c["as_of_date"], meta[root], edges.get(root, []))
        if review and c["sample_id"] in REVIEWED:
            why, review = f"{why} | {REVIEWED[c['sample_id']]}", None
        review_left += bool(review)
        counts[status] += 1
        print(
            f"{c['sample_id']} {meta[root]['so_ky_hieu']} {status}: {why}"
            + (f"  [REVIEW: {review}]" if review else "")
        )
        c["expected_validity"] = {root: status}
        out_lines.append(json.dumps(c, ensure_ascii=False))
    eol = cr + lf if crlf else lf
    text = eol.join(out_lines) + eol
    DATASET.write_bytes(text.encode("utf-8"))
    print(dict(counts), f"| cần review: {review_left}")
    print("->", DATASET)


if __name__ == "__main__":
    main()
