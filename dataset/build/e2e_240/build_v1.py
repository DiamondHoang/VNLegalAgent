"""Dựng lại bộ E2E 240 câu: dễ/vừa/khó chia đều (80/80/80), ~50% câu liên quan sửa đổi / chuỗi thay đổi hiệu lực.

Chạy từ gốc repo:  .venv/Scripts/python.exe dataset/build/e2e_240/build_v1.py
Không gọi LLM. Nguồn: data/cleaned/{metadata,content,relationships}.parquet (+ tập e2e hiện có để giữ các câu không có chuỗi).

Cấu trúc 240 câu:
  easy   80  một điều/khoản, không chuỗi (giữ từ bộ cũ: single_provision, seed_single_provision)
  medium 80  40 nhiều khoản không chuỗi (giữ: multiple_provisions) + 40 'amend_provision' (đúng 1 văn bản sửa đổi, bổ sung)
  hard   80  'chain_validity': văn bản gốc bị >=2 văn bản tác động hoặc chuỗi >=2 bậc (A <- B <- C); hỏi hiệu lực tại một ngày
Đáp án trích nguyên văn từ chỉ thị trong văn bản tác động + ngày hiệu lực trong metadata; chưa có chuyên gia pháp lý duyệt.
Mỗi nhóm văn bản (gốc + chuỗi sửa đổi) tối đa 3 câu.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend/src"))
from processing.chunk_documents import complete_chunks  # noqa: E402
from vnlegalagent.contracts.dataset import DOMAINS, DatasetSample  # noqa: E402

OUT = ROOT / "dataset/build/e2e_240/backup/e2e_240_v1.jsonl"  # bộ cũ (v1); bộ chính e2e_240.jsonl do build_e2e_240_v3.py dựng
TODAY_CAP = "2026-11-25"  # không hỏi ngày sau thời điểm dữ liệu
EFFECT = {"Bãi bỏ", "Thay thế", "Sửa đổi, bổ sung", "Tạm ngưng hiệu lực", "Đình chỉ thi hành", "Đính chính", "Bổ sung"}
REL_VERB = {"Bãi bỏ": "bãi bỏ", "Thay thế": "thay thế", "Sửa đổi, bổ sung": "sửa đổi, bổ sung", "Bổ sung": "bổ sung",
            "Tạm ngưng hiệu lực": "tạm ngưng hiệu lực", "Đình chỉ thi hành": "đình chỉ thi hành", "Đính chính": "đính chính"}
KEEP_EASY = {"single_provision", "seed_single_provision"}
KEEP_MEDIUM = "multiple_provisions"
N_MEDIUM_AMEND, N_HARD, N_MEDIUM_KEEP = 40, 80, 40
MAX_PER_GROUP = 3
MAX_PER_GROUP_HARD = 8  # chuỗi sâu hiếm: nhóm có nhiều ngày thay đổi được hỏi thêm một mốc

DOMAIN_PATTERNS = [
    ("xu_phat_hanh_chinh", r"xử phạt|xử lý vi phạm hành chính|thi hành án|an ninh"),
    ("thue", r"\bthuế\b|\bphí\b|lệ phí|ngân sách|tài chính|kế toán|tài sản công|quyết toán"),
    ("dat_dai", r"đất đai|thuê đất|sử dụng đất|giá đất|thu hồi đất|nhà ở|xây dựng|quy hoạch|bất động sản"),
    ("moi_truong", r"môi trường|chất thải|khí thải|nước thải|tài nguyên|khoáng sản|nông nghiệp|lâm nghiệp"),
    ("doanh_nghiep", r"doanh nghiệp|đăng ký kinh doanh|hộ kinh doanh|hợp tác xã|đầu tư|khoa học|công nghệ|thương mại|dữ liệu|thủ tục hành chính|giao thông|đường sắt|vận tải"),
    ("lao_dong", r"lao động|tiền lương|bảo hiểm|hưu trí|khuyết tật|công tác chuyên trách|giáo dục|nhà giáo|đào tạo|viên chức|công chức|y tế|học phí|dân số|cán bộ"),
]
NGANH_DOMAIN = {"Lao động - Thương binh và Xã hội": "lao_dong", "Tài chính": "thue", "Xây dựng": "dat_dai",
                "Nông nghiệp và Môi trường": "moi_truong", "Tư pháp": "xu_phat_hanh_chinh", "Thanh tra": "xu_phat_hanh_chinh",
                "Khoa học và công nghệ": "doanh_nghiep", "Kế hoạch và Đầu tư": "doanh_nghiep", "Y tế": "lao_dong",
                "Giáo dục và Đào tạo": "lao_dong", "Nội vụ": "lao_dong"}


def iso(value):
    try:
        return datetime.strptime(value or "", "%d/%m/%Y").date().isoformat()
    except ValueError:
        return None


def classify(m) -> str | None:
    text = ((m.get("title") or "") + " " + (m.get("linh_vuc") or "")).lower()
    for name, pattern in DOMAIN_PATTERNS:
        if re.search(pattern, text):
            return name
    return NGANH_DOMAIN.get(m.get("nganh") or "")


def one_line(s: str) -> str:
    return " ".join((s or "").split())


class Corpus:
    def __init__(self) -> None:
        self.meta = {str(m["id"]): m for m in pq.read_table(ROOT / "data/cleaned/metadata.parquet").to_pylist()}
        self.html = {str(m["id"]): m["content_html"] for m in pq.read_table(ROOT / "data/cleaned/content.parquet").to_pylist()}
        self.incoming: dict[str, list[tuple[str, str]]] = defaultdict(list)  # văn bản bị tác động -> [(văn bản tác động, quan hệ)]
        self.neighbors: dict[str, set[str]] = defaultdict(set)
        parent = {d: d for d in self.meta}

        def find(d):
            while parent[d] != d:
                parent[d] = parent[parent[d]]
                d = parent[d]
            return d

        for e in pq.read_table(ROOT / "data/cleaned/relationships.parquet").to_pylist():
            a, b = str(e["doc_id"]), str(e["other_doc_id"])
            if a not in self.meta or b not in self.meta or a == b:
                continue
            self.neighbors[a].add(b)
            self.neighbors[b].add(a)
            if e["relationship"] in EFFECT:
                self.incoming[b].append((a, e["relationship"]))
            if e["relationship"] in EFFECT | {"Hợp nhất"}:
                parent[find(a)] = find(b)
        groups = defaultdict(list)
        for d in self.meta:
            groups[find(d)].append(d)
        self.group = {d: min(groups[find(d)]) for d in self.meta}
        self._chunks: dict[str, list[dict]] = {}

    def chunks(self, d: str) -> list[dict]:
        if d not in self._chunks:
            self._chunks[d] = complete_chunks(d, self.html[d], self.meta[d], Counter()) if d in self.html else []
        return self._chunks[d]

    def effective(self, d: str) -> str | None:
        return iso(self.meta[d].get("ngay_co_hieu_luc"))

    def chain(self, root: str):
        """BFS ngược theo cạnh hiệu lực pháp lý: [(tác động, quan hệ, bị tác động)], độ sâu lớn nhất."""
        seen, queue, edges = {root: 0}, [root], []
        while queue:
            n = queue.pop(0)
            for a, rel in self.incoming.get(n, []):
                edges.append((a, rel, n))
                if a not in seen:
                    seen[a] = seen[n] + 1
                    queue.append(a)
        return edges, max(seen.values())

    def directive(self, actor: str, target: str) -> dict | None:
        """Chunk của văn bản tác động nêu chỉ thị lên văn bản đích (chứa số hiệu, không phải phần 'Căn cứ')."""
        key = self.meta[target].get("so_ky_hieu")
        if not key:
            return None
        best = None
        for c in self.chunks(actor):
            text = c["content_text"]
            if key not in text or c["chunk_type"] == "table" or "<td" in text or "<tr" in text or re.match(r"\s*Căn cứ", text) or len(text) > 2500:
                continue
            score = (bool(re.search(r"bãi bỏ|thay thế|sửa đổi|bổ sung|hết hiệu lực|đính chính|tạm ngưng|đình chỉ", text, re.I)),
                     -len(text))
            if best is None or score > best[0]:
                best = (score, c)
        return best[1] if best else None


DOC_TYPE = r"(?:Nghị quyết|Quyết định|Thông tư|Nghị định|Luật|Pháp lệnh|Chỉ thị)"
PART_WORD = r"(?:điều|khoản|điểm|chương|mục|phụ lục|biểu mẫu|danh mục|cụm từ|thứ tự)"


def whole_document(text: str, key: str, rel: str) -> bool | None:
    """True: chỉ thị bãi bỏ/thay thế TOÀN BỘ văn bản đích (chắc chắn); False: chỉ một phần (chắc chắn); None: không xác định."""
    t = one_line(text)
    k = re.escape(key)
    if rel not in {"Bãi bỏ", "Thay thế"}:
        return None
    if re.match(rf"(?:\d+\.\s*)?{DOC_TYPE}\s+(?:số\s+)?{k}", t, re.I):
        return True  # mục trong danh sách văn bản bị bãi bỏ/thay thế
    if re.search(rf"(?:bãi bỏ|thay thế)\s+(?:toàn bộ\s+)?{DOC_TYPE}\s+(?:số\s+)?{k}", t, re.I):
        return True
    if re.search(rf"{PART_WORD}[^.;:“”]{{0,90}}?{DOC_TYPE}\s+(?:số\s+)?{k}", t, re.I):
        return False
    return None


def excerpt(text: str, key: str, before: int = 120, after: int = 280) -> str:
    t = one_line(text)
    i = t.find(key)
    if i < 0 or len(t) <= before + after:
        return t[: before + after]
    s, e = max(0, i - before), min(len(t), i + after)
    return ("…" if s else "") + t[s:e] + ("…" if e < len(t) else "")


def label_of(text: str) -> str | None:
    head = one_line(text.split("“")[0])[:240]  # chỉ xét câu chỉ thị, không xét nội dung trích dẫn
    m = re.search(r"(?:(điểm\s+[a-zđ]\d?)\s+)?(?:(khoản\s+\d+[a-z]?)\s+)?(Điều\s+\d+[a-z]?)", head)
    if not m:
        return None
    return " ".join(p for p in (m[1], m[2], m[3]) if p)


def build() -> list[dict]:
    cp = Corpus()
    meta = cp.meta
    old = [json.loads(s) for s in OUT.read_text(encoding="utf-8").splitlines() if s.strip()]
    rows: list[dict] = []
    used_group: Counter = Counter()
    used_q: set[str] = set()

    for r in old:  # giữ nguyên các câu không chuỗi
        if r["category"] in KEEP_EASY:
            rows.append(r)
    mult = [r for r in old if r["category"] == KEEP_MEDIUM]
    by_dom = defaultdict(list)
    for r in mult:
        by_dom[r["domain"]].append(r)
    picked = []
    while len(picked) < N_MEDIUM_KEEP and any(by_dom.values()):
        for d in DOMAINS:
            if by_dom[d] and len(picked) < N_MEDIUM_KEEP:
                picked.append(by_dom[d].pop(0))
    rows += picked
    for r in rows:
        used_group[r["source_group_id"]] += 1
        used_q.add(r["question"])

    def make(root, difficulty, category, question, evidence, answer, as_of, validity, rationale, dom):
        evidence = list({c["chunk_id"]: c for c in evidence}.values())
        row = dict(
            record_type="e2e", sample_id="", question=question, as_of_date=as_of, source_group_id=cp.group[root],
            category=category, domain=dom, difficulty=difficulty,
            expected_route="LEGAL_DOCUMENT_RETRIEVAL" if meta[root]["so_ky_hieu"] in question else "HYBRID_RETRIEVAL",
            root_doc_ids=[root], reference_doc_ids=list(dict.fromkeys(c["doc_id"] for c in evidence)),
            reference_context_ids=[c["chunk_id"] for c in evidence],
            required_evidence_groups=[[c["chunk_id"]] for c in evidence],
            related_doc_count=len(cp.neighbors[root]), expected_validity=validity,
            context=[c["content_text"] for c in evidence], groundtruth=answer,
            annotation_metadata=dict(method="source_grounded_extractive_v2", snapshot="data/cleaned", rationale=rationale,
                                     provenance="cleaned Parquet; relationships.parquet; processing/chunk_documents.py"),
        )
        DatasetSample.model_validate(row)
        return row

    def pick(cands, n, difficulty_label):
        cap = MAX_PER_GROUP_HARD if difficulty_label == 'hard' else MAX_PER_GROUP
        """Chọn n ứng viên xoay vòng theo lĩnh vực, tôn trọng giới hạn nhóm."""
        out, queues = [], {d: [c for c in cands if c["dom"] == d] for d in DOMAINS}
        while len(out) < n and any(queues.values()):
            for d in DOMAINS:
                while queues[d]:
                    c = queues[d].pop(0)
                    if used_group[cp.group[c["root"]]] >= cap or c["question"] in used_q:
                        continue
                    out.append(c)
                    used_group[cp.group[c["root"]]] += 1
                    used_q.add(c["question"])
                    break
                if len(out) >= n:
                    break
        return out

    # ---- medium: đúng một sửa đổi, bổ sung lên một điều/khoản
    amend = []
    for root, links in sorted(cp.incoming.items()):
        m = meta[root]
        if not m.get("so_ky_hieu") or not cp.effective(root):
            continue
        dom = classify(m)
        if dom is None:
            continue
        for actor, rel in links:
            eff = cp.effective(actor)
            if rel != "Sửa đổi, bổ sung" or not eff or eff > TODAY_CAP or eff < cp.effective(root):
                continue
            for c in cp.chunks(actor):
                t = c["content_text"]
                if (c["chunk_type"] in ("khoản", "điều", "điểm") and re.match(r"(Sửa đổi|Bổ sung)", t) and "“" in t
                        and 120 <= len(t) <= 1800 and m["so_ky_hieu"] in (meta[actor]["title"] or "") + t):
                    label = label_of(t)
                    if not label:
                        continue
                    q = (f"Theo {one_line(m['title'])}, nội dung {label} được quy định như thế nào tính đến ngày "
                         f"{date.fromisoformat(eff):%d/%m/%Y}, có văn bản nào sửa đổi hoặc bổ sung không?")
                    amend.append(dict(root=root, actor=actor, chunk=c, label=label, eff=eff, dom=dom, question=q))
    # mỗi (root, nhãn) một câu
    seen_label, uniq = set(), []
    for c in amend:
        k = (c["root"], c["label"])
        if k not in seen_label:
            seen_label.add(k)
            uniq.append(c)
    for c in pick(uniq, N_MEDIUM_AMEND, "medium"):
        root, actor, m, a = c["root"], c["actor"], meta[c["root"]], meta[c["actor"]]
        answer = (f"{c['label']} {m['so_ky_hieu']} đã được {a['so_ky_hieu']} sửa đổi, bổ sung (có hiệu lực từ "
                  f"{date.fromisoformat(c['eff']):%d/%m/%Y}). Nội dung theo văn bản sửa đổi: {c['chunk']['content_text']}")
        rows.append(make(root, "medium", "amend_provision", c["question"], [c["chunk"]], answer, c["eff"], None,
                         "Một văn bản sửa đổi, bổ sung tác động lên điều/khoản; đáp án là nội dung sau sửa đổi.", c["dom"]))

    # ---- hard: chuỗi nhiều văn bản/nhiều bậc, hỏi hiệu lực tại một ngày
    hard = []
    for root in sorted(cp.incoming):
        m = meta[root]
        if not m.get("so_ky_hieu") or not cp.effective(root) or classify(m) is None:
            continue
        edges, depth = cp.chain(root)
        if not (depth >= 2 or len({e[0] for e in edges}) >= 2):
            continue
        resolved, seen_edge = [], set()
        for actor, rel, target in edges:
            norm = (re.sub(r"\s+", "", (meta[actor].get("so_ky_hieu") or "").replace("С", "C")), target)  # cùng văn bản bị trùng bản ghi trong kho
            if norm in seen_edge:
                continue
            eff, ch = cp.effective(actor), cp.directive(actor, target)
            if eff and eff <= TODAY_CAP and ch:
                seen_edge.add(norm)
                resolved.append((actor, rel, target, eff, ch, whole_document(ch["content_text"], meta[target]["so_ky_hieu"], rel)))
        if len({re.sub(r"\s+", "", meta[r[0]].get("so_ky_hieu") or "") for r in resolved}) < (1 if depth >= 2 else 2):
            continue
        resolved.sort(key=lambda r: r[3])
        dates = sorted({r[3] for r in resolved})
        variants = [dates[-1]]  # trạng thái sau thay đổi cuối
        if len(dates) >= 2:
            variants.append(dates[-2])  # trạng thái trước thay đổi cuối
        variants += [d for d in dates[:-1][::-1] if d not in variants]  # mọi mốc đổi trước đó, gần nhất trước
        if False:
            variants.append(dates[0])  # trạng thái sau thay đổi đầu tiên
        for as_of in dict.fromkeys(v for v in variants if v >= cp.effective(root)):  # không hỏi trước ngày văn bản gốc có hiệu lực
            active = [r for r in resolved if r[3] <= as_of]
            lines, validity, uncertain, direct = [], "CON_HIEU_LUC", False, False
            for actor, rel, target, eff, ch, whole in active:
                a, t = meta[actor], meta[target]
                direct = direct or target == root
                if target == root and rel in {"Bãi bỏ", "Thay thế"} and whole is None:
                    uncertain = True  # chưa xác định phạm vi: không gán trạng thái kỳ vọng
                kind = "toàn bộ" if whole else "một phần" if whole is False else ""
                lines.append(f"{a['so_ky_hieu']} {REL_VERB[rel]} {t['so_ky_hieu']}{' ' + kind if kind else ''} (hiệu lực từ "
                             f"{date.fromisoformat(eff):%d/%m/%Y}): «{excerpt(ch['content_text'], t['so_ky_hieu'])}»")
                if target == root and whole and rel in {"Bãi bỏ", "Thay thế"}:
                    validity = "HET_HIEU_LUC_TOAN_BO"
                elif target == root and whole is False and validity == "CON_HIEU_LUC":
                    validity = "HET_HIEU_LUC_MOT_PHAN"  # bị bãi bỏ/thay thế một phần (sửa đổi, bổ sung không làm hết hiệu lực)
            if not direct:
                continue  # chưa có văn bản nào tác động trực tiếp lên văn bản gốc tại ngày này: câu không đủ ý nghĩa
            else:
                head = {None: "đã bị bãi bỏ hoặc thay thế (phạm vi xem đoạn chỉ thị bên dưới)",
                        "HET_HIEU_LUC_TOAN_BO": "đã hết hiệu lực toàn bộ",
                        "HET_HIEU_LUC_MOT_PHAN": "đã hết hiệu lực một phần (các phần bị bãi bỏ/thay thế nêu bên dưới, phần còn lại vẫn có hiệu lực)",
                        "CON_HIEU_LUC": "vẫn còn hiệu lực nhưng đã bị tác động bởi các văn bản sau" if direct
                        else "vẫn còn hiệu lực (chưa có văn bản nào tác động trực tiếp lên nó); các thay đổi trong chuỗi liên quan"}[validity]
                answer = f"Tính đến {date.fromisoformat(as_of):%d/%m/%Y}, {m['so_ky_hieu']} {head}. Chuỗi thay đổi theo thời gian: " + "; ".join(lines) + "."
            if uncertain and validity in {"CON_HIEU_LUC", "HET_HIEU_LUC_MOT_PHAN"}:
                validity = None
            question = (f"Theo {one_line(m['title'])}, tính đến ngày {date.fromisoformat(as_of):%d/%m/%Y} văn bản này còn hiệu lực áp dụng "
                        f"không, và những văn bản nào đã làm thay đổi hiệu lực của nó?")
            evid = [r[4] for r in active] or [r[4] for r in resolved[:1]]
            hard.append(dict(root=root, as_of=as_of, question=question, evidence=evid[:6], answer=answer,
                             validity={root: validity} if validity else None, dom=classify(m)))
    hard_pick = pick([dict(c, root=c["root"]) for c in hard], N_HARD, "hard")
    for c in hard_pick:
        rows.append(make(c["root"], "hard", "chain_validity", c["question"], c["evidence"], c["answer"], c["as_of"], c["validity"],
                         "Chuỗi văn bản tác động lên văn bản gốc; hiệu lực suy từ ngày hiệu lực metadata và loại chỉ thị.", c["dom"]))

    order = {"easy": 0, "medium": 1, "hard": 2}
    rows.sort(key=lambda r: (order[r["difficulty"]], r["domain"], r["sample_id"] or r["question"]))
    for i, r in enumerate(rows, 1):
        r["sample_id"] = f"e2e-240-{i:03d}"
    return rows


def main() -> None:
    rows = build()
    for r in rows:
        DatasetSample.model_validate(r)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), Counter(r["difficulty"] for r in rows))
    print(Counter(r["category"] for r in rows))
    print(Counter((r["difficulty"], r["domain"]) for r in rows))
    print("chuỗi/sửa đổi:", sum(r["category"] in {"amend_provision", "chain_validity"} for r in rows))


if __name__ == "__main__":
    main()
