"""Dựng bộ E2E 240 câu v4: cân bằng đều lĩnh vực (6 x 40), độ khó (3 x 80), route (2 x 120).

Chạy từ gốc repo:  python -X utf8 dataset/build/e2e_240/build_v4.py  ->  dataset/e2e/e2e_240.jsonl
Đầu vào: backup/e2e_240_v3.jsonl (bản v3), v3_candidates.jsonl (đã mất cùng script sinh), data/v4_clusters.json, questions.py, data/v4_quota.json.
Không gọi LLM. Câu hỏi mới viết thủ công (questions.py); đáp án trích nguyên văn từ kho (data/cleaned).

Độ khó: easy = 1 đơn vị pháp lý; medium = 2 đơn vị (hoặc có sửa đổi); hard = 3 đơn vị trở lên (hoặc cặp trước/sau sửa đổi).
Mỗi ô (lĩnh vực x route x độ khó) có 6 hoặc 7 câu theo v4_quota.json (tổng từng chiều đúng 40/120/80).
"""
from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v1 as old  # noqa: E402
from questions import Q  # noqa: E402
from vnlegalagent.contracts.dataset import DatasetSample  # noqa: E402

B = Path(__file__).resolve().parent
OUT = ROOT / "dataset/e2e/e2e_240.jsonl"
HY, DOC = "HYBRID_RETRIEVAL", "LEGAL_DOCUMENT_RETRIEVAL"
METHOD = "source_grounded_extractive_v4"
SINGLE_BAD_LABEL = re.compile(r"Tổ chức thực hiện|Giải thích từ ngữ|hiệu lực|Cung cấp thông tin|Sửa đổi, bổ sung một số điều|Căn cứ", re.I)


def read_jsonl(p: Path):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


def main() -> None:
    cp = old.Corpus()
    meta = cp.meta
    v3 = read_jsonl(B / "backup/e2e_240_v3.jsonl")
    v1 = read_jsonl(B / "backup/e2e_240_v1.jsonl")
    quota = {tuple(k.split("|")): v for k, v in json.loads((B / "data/v4_quota.json").read_text(encoding="utf-8")).items()}
    clusters = json.loads((B / "data/v4_clusters.json").read_text(encoding="utf-8"))

    need = {cid for _, _, ids in clusters for cid in ids}
    cand: dict[str, dict] = {}
    for line in (B / "v3_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        if '"chunk_id": "' in line:
            cid = line.split('"chunk_id": "', 1)[1].split('"', 1)[0]
            if cid in need:
                cand[cid] = json.loads(line)
    assert need <= set(cand), "thiếu ứng viên"

    rows: list[dict] = []
    cell_of = lambda r: (r["domain"], r["expected_route"], r["difficulty"])  # noqa: E731
    used_q: set[tuple] = set()

    def tidy(t: str) -> str:
        t = re.sub(r"\s+/", "/", unicodedata.normalize("NFC", t).replace("'", ""))
        t = re.sub(r"\bT(.nh)\b", r"t\1", t)
        return re.sub(r"\bTh(.nh phố)\b", r"th\1", t)

    def prov(doc: str) -> str:
        co = re.sub(r"^CT\s+", "", meta[doc].get("co_quan_ban_hanh") or "")
        return tidy(re.sub(r"^(HĐND|UBND|Hội đồng nhân dân|Ủy ban nhân dân)\s*", "", co).strip())

    # ---- câu mới viết thủ công (từ cụm điều khoản)
    for k, (route_k, diff, body) in Q.items():
        dom, _n, ids = clusters[k]
        chunks = [cand[i] for i in ids]
        root = chunks[0]["doc"]
        m = meta[root]
        local = m.get("pham_vi") != "Trung ương"
        route = HY if route_k == "H" else DOC
        if route == HY:
            if "{PROV}" in body:
                assert local and prov(root), (k, root)
                q = body.replace("{PROV}", prov(root))
            else:
                assert not local, f"cụm {k}: văn bản địa phương nhưng câu không nêu tỉnh"
                q = body
        else:
            who = "" if not local else f" của {re.sub(r'^CT\s+', '', m.get('co_quan_ban_hanh') or '')}"
            q = tidy(f"Theo {m['loai_van_ban']} {m['so_ky_hieu']}{who}, {body}")
        if not q.endswith("?"):
            q += "?"
        eff = chunks[0]["eff"]
        as_of = eff if eff >= "2026-01-01" else "2026-01-01"
        used_q.add((q, as_of))
        evidence = [dict(chunk_id=c["chunk_id"], doc_id=c["doc"], text=c["text"]) for c in chunks]
        cat = ("hybrid_" if route == HY else "doc_") + ("multi_hard" if diff == "hard" else "multiple")
        row = dict(
            record_type="e2e", sample_id="", question=q, as_of_date=as_of, source_group_id=chunks[0]["group"], category=cat,
            domain=chunks[0]["dom"], difficulty=diff, expected_route=route, root_doc_ids=[root],
            reference_doc_ids=[root], reference_context_ids=[c["chunk_id"] for c in chunks],
            required_evidence_groups=[[c["chunk_id"]] for c in chunks], related_doc_count=len(cp.neighbors[root]),
            expected_validity=None, context=[c["text"] for c in chunks],
            groundtruth=f"{chunks[0]['so']}: " + " ".join(c["text"] for c in chunks),
            annotation_metadata=dict(method=METHOD, snapshot="data/cleaned",
                                     rationale=f"Tổng hợp {len(chunks)} đơn vị pháp lý liền kề trong cùng một điều.",
                                     provenance="cleaned Parquet; processing/chunk_documents.py; câu hỏi viết thủ công"),
        )
        DatasetSample.model_validate(row)
        rows.append(row)

    # ---- thêm câu document easy cho ô thiếu: lấy từ bộ v1 (single_provision) như v3
    used_chunks = {i for r in v3 for i in r["reference_context_ids"]} | {i for r in rows for i in r["reference_context_ids"]}
    v1_single = []
    for r in v1:
        if r["category"] != "single_provision":
            continue
        lab = (re.findall(r"“([^”]+)”", r["question"]) or [""])[-1]
        gt = re.sub(r"\s+", " ", r["groundtruth"]).split(":", 1)[-1].strip()
        if re.fullmatch(r"Tổ chức thực hiện|Giải thích từ ngữ|Hiệu lực thi hành", lab.strip(), re.I) or len(gt) < 60:
            continue
        v1_single.append(r)

    # ---- chọn lại từ v3 theo quota từng ô (giữ nguyên cặp hai mốc ngày)
    rng = random.Random(20261127)
    have = Counter(cell_of(r) for r in rows)
    groups: dict[tuple, list[list[dict]]] = defaultdict(list)
    by_q: dict[tuple, list[dict]] = defaultdict(list)
    for r in v3:
        by_q[(r["question"],) + cell_of(r)].append(r)
    for key, g in by_q.items():
        groups[key[1:]].append(g)
    for cell, tgt in sorted(quota.items()):
        gs = groups[cell]
        rng.shuffle(gs)
        # ưu tiên đa dạng category trong ô easy
        gs.sort(key=lambda g: g[0]["category"])
        gs = sorted(gs, key=lambda g: rng.random()) if cell[2] != "easy" else gs
        if cell[2] == "easy":
            buckets = defaultdict(list)
            for g in gs:
                buckets[g[0]["category"]].append(g)
            gs = []
            while any(buckets.values()):
                for c in list(buckets):
                    if buckets[c]:
                        gs.append(buckets[c].pop(rng.randrange(len(buckets[c]))))
        for g in gs:
            if have[cell] + len(g) <= tgt:
                for r in g:
                    rows.append(r)
                have[cell] += len(g)
            if have[cell] == tgt:
                break
        if have[cell] < tgt and cell[1] == DOC and cell[2] == "easy":
            taken = {i for r in rows for i in r["reference_context_ids"]}
            for r in [x for x in v1_single if x["domain"] == cell[0] and not set(x["reference_context_ids"]) & taken]:
                if have[cell] >= tgt:
                    break
                ev = [dict(chunk_id=i, doc_id=r["reference_doc_ids"][0], text=t) for i, t in zip(r["reference_context_ids"], r["context"], strict=True)]
                row = dict(r, category="doc_single", difficulty="easy", expected_route=DOC, context=[e["text"] for e in ev])
                row["annotation_metadata"] = dict(method=METHOD, snapshot="data/cleaned",
                                                  rationale="Tra cứu một đơn vị pháp lý đầy đủ có nêu tên văn bản.",
                                                  provenance="cleaned Parquet; processing/chunk_documents.py; câu hỏi viết thủ công")
                DatasetSample.model_validate(row)
                rows.append(row)
                have[cell] += 1
        if have[cell] != tgt:
            print("THIẾU Ô", cell, have[cell], "/", tgt)

    order = {"easy": 0, "medium": 1, "hard": 2}
    rows.sort(key=lambda r: (r["expected_route"] != HY, order[r["difficulty"]], r["category"], r["domain"], r["question"], r["as_of_date"]))
    for i, r in enumerate(rows, 1):
        r["sample_id"] = f"e2e-240-{i:03d}"
        DatasetSample.model_validate(r)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), Counter(r["expected_route"] for r in rows), Counter(r["difficulty"] for r in rows), Counter(r["domain"] for r in rows))
    print(Counter(r["category"] for r in rows))


if __name__ == "__main__":
    main()
