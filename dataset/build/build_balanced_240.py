"""Create the 240-case temporal benchmark from local corpus snapshots."""

import json
import re
from collections import Counter
from datetime import date as Date
from datetime import datetime, timedelta
from pathlib import Path
from random import Random

import pyarrow.parquet as pq
from temporal_histories import add_histories

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset/e2e"


def read(name):
    return pq.read_table(ROOT / "data/cleaned" / f"{name}.parquet").to_pylist()


def records(p):
    return list(map(json.loads, p.read_text(encoding="utf8").splitlines()))


v = records(DATA / "e2e_240.jsonl")
d = records(ROOT / "dataset/build/e2e_240/backup/e2e_240_v1.jsonl")
m, r = read("metadata"), read("relationships")
M = {x["id"]: x for x in m}
g = {}
for x in r:
    i, j = x["doc_id"], x["other_doc_id"]
    if i in M and j in M and x["relationship"].startswith("Sửa"):
        g.setdefault(j, set()).add(i)

wanted = set(g)
wanted |= {j for i in list(wanted) for j in g[i]}
wanted |= {j for i in list(wanted) for j in g.get(i, [])}
impacts = {key: set(value) for key, value in g.items()}
for edge in r:
    if edge["other_doc_id"] in impacts and edge["relationship"] in {
        "Bãi bỏ",
        "Thay thế",
    }:
        impacts[edge["other_doc_id"]].add(edge["doc_id"])
        wanted.add(edge["doc_id"])
chunks = {}
for line in (ROOT / "data/processed/document_chunks.json").open(encoding="utf8"):
    if not line.startswith("{"):
        continue
    i = line.split('"')[3].split("_")[0]
    if i in wanted:
        chunks.setdefault(i, []).append(json.loads(line.strip().rstrip(",")))


def date(x):
    return datetime.strptime(x, "%d/%m/%Y").date().isoformat() if x else None


def candidates():
    for i in sorted(g):
        a = M[i]
        if a["tinh_trang_hieu_luc"] != "Hết hiệu lực một phần" or len(g[i]) != 1:
            continue
        j = next(iter(g[i]))
        b = M[j]
        day = date(b["ngay_co_hieu_luc"])
        if (
            not day
            or not date(a["ngay_co_hieu_luc"])
            or day <= date(a["ngay_co_hieu_luc"])
            or day > "2026-12-14"
            or day >= (date(a["ngay_het_hieu_luc"]) or "9999")
        ):
            continue
        for c in chunks[j]:
            s = c["content_text"].strip()
            h = re.match(
                r"(?i)(?:Sửa đổi(?:,? bổ sung)?|Bổ sung) ((?:điểm [a-zđ] )?(?:khoản \d+[a-z]? )?Điều \d+[a-z]?)\b",
                s,
            )
            if not h or not (
                100 < len(s) < 1550
                and "như sau" in s[:250]
                and s[-1] in '”".;’'
                and "<table" not in s
            ):
                continue
            if a["so_ky_hieu"] not in b["title"] + " " + str(c):
                continue
            yield i, j, c, h[1], day


seen = {c for x in v if "changed" in x["category"] for c in x["reference_context_ids"]}


def units(i, h):
    labels = re.findall(r"(?:điểm|khoản|điều) [\w]+", h.lower())
    for c in chunks[i]:
        path = json.dumps(c["hierarchy_path"], ensure_ascii=False).lower()
        if all('"' + label + '"' in path for label in labels) and path.count(
            '"nhãn"'
        ) >= len(labels):
            yield c


def valid():
    for i, j, c, h, day in candidates():
        if (
            c["chunk_id"] in seen
            or i in ["183624", "183632", "183641", "187822", "185124", "184173"]
            or not c["content_text"].endswith(("”.", "”", '"', '".'))
        ):
            continue
        old = list(units(i, h))
        if not old or len(old) > 5 or len(old[0]["content_text"]) < 25:
            continue
        yield i, j, c, h, day, old


pairs = [
    t for t in valid() if t[0] not in ("179406", "178665", "184630", "179635", "187611")
]
pairs = [t for t in pairs if t[0] != "179201"] + [t for t in pairs if t[0] == "179201"][
    :9
]

DOC, HY = "LEGAL_DOCUMENT_RETRIEVAL", "HYBRID_RETRIEVAL"
changed = [x for x in v if "changed" in x["category"]]
for x in changed:
    x["difficulty"] = "medium"
    x["annotation_metadata"]["provenance"] = f"e2e_240.jsonl {x['sample_id']}"
for index in (112, 113):
    x = d[index - 1]
    i = x["root_doc_ids"][0]
    j = x["reference_doc_ids"][0]
    assert j in g[i] and x["as_of_date"] == date(M[j]["ngay_co_hieu_luc"])
    x.update(
        category="doc_changed",
        difficulty="medium",
        expected_validity={i: "HET_HIEU_LUC_MOT_PHAN"},
    )
    x["annotation_metadata"]["provenance"] = f"e2e_240_v1.jsonl {x['sample_id']}"
    changed.append(x)


def make(i, q, day, domain, groups, answer, hybrid, hard=False, before=False):
    ids = [part[0]["doc_id"] for part in groups]
    assert len(ids) == len(set(ids)) and ids[0] == i
    assert all(date(M[t]["ngay_co_hieu_luc"]) <= day for t in ids)
    assert all(t in impacts[i] for t in ids[1:])
    evidence = [[c["chunk_id"] for c in part] for part in groups]
    changed.append(
        {
            "record_type": "e2e",
            "question": q,
            "as_of_date": day,
            "domain": domain,
            "source_group_id": i,
            "root_doc_ids": [i],
            "reference_doc_ids": ids,
            "expected_route": HY if hybrid else DOC,
            "difficulty": "hard" if hard else "medium",
            "category": ("hybrid" if hybrid else "doc")
            + ("_changed_chain" if hard else "_changed_pair"),
            "related_doc_count": len(g[i]),
            "expected_validity": {
                i: "CON_HIEU_LUC" if before else "HET_HIEU_LUC_MOT_PHAN"
            },
            "reference_context_ids": [cid for group in evidence for cid in group],
            "required_evidence_groups": evidence,
            "context": [c["content_text"] for part in groups for c in part],
            "groundtruth": answer,
            "annotation_metadata": {
                "method": "source_grounded_temporal",
                "snapshot": "data/cleaned",
                "provenance": "data/processed/document_chunks.json + metadata and relationships",
                "rationale": " → ".join(
                    f"{M[t]['so_ky_hieu']} ({date(M[t]['ngay_co_hieu_luc'])})"
                    for t in ids
                ),
            },
        }
    )


topics = {
    5: "Hoạt động đầu tư từ những quỹ bảo hiểm nào thuộc phạm vi điều chỉnh của quy định về đầu tư quỹ do Bảo hiểm xã hội Việt Nam quản lý?",
    6: "Tại Gia Lai, quy định phân công thực hiện nhiệm vụ quản lý nhà nước về giá có phạm vi điều chỉnh thế nào?",
    7: "Ở Gia Lai, trách nhiệm lập phương án giá của tổ chức, cá nhân kinh doanh hàng hóa, dịch vụ được quy định ra sao?",
    8: "Ở Huế, UBND cấp xã phải tổ chức rà soát và lập danh mục các thửa đất nhỏ hẹp, xen kẹt do Nhà nước quản lý vào thời điểm nào?",
    9: "Ở Huế, sau khi kết thúc lấy ý kiến về danh mục thửa đất nhỏ hẹp, xen kẹt, cơ quan quản lý đất đai cấp xã phải làm gì và trong bao lâu?",
    10: "Ở Huế, khi nhận báo cáo của cơ quan quản lý đất đai cấp xã về các thửa đất nhỏ hẹp, xen kẹt, thời hạn và trách nhiệm xử lý là gì?",
    12: "Tại Gia Lai, UBND cấp xã phải tuân thủ nguyên tắc gì khi điều chỉnh cục bộ quy hoạch đô thị và nông thôn đã được UBND tỉnh phê duyệt?",
    14: "Ở Tuyên Quang, nghị quyết về chế độ công tác phí, chi hội nghị và tiếp khách điều chỉnh những nội dung nào?",
    16: "Ở Cà Mau, việc tổ chức cấp C/O và văn bản chấp thuận trong lĩnh vực xuất nhập khẩu phải tuân theo nguyên tắc nào?",
    17: "Theo bảng giá đất của Cà Mau, thế nào là thửa đất chưa có cơ sở hạ tầng thuận lợi về giao thông thủy, bộ?",
    19: "Tại Bắc Ninh, chính sách dành cho trường THPT chuyên và trường THCS trọng điểm có phạm vi điều chỉnh như thế nào?",
    23: "Khi đấu thầu quốc tế lựa chọn nhà đầu tư dự án đầu tư kinh doanh, hồ sơ mời thầu được phát hành và thu phí thế nào?",
    25: "Tại Đồng Nai, trường hợp nào được áp dụng hình thức lựa chọn nhà đầu tư đặc biệt đối với dự án BT?",
    28: "Tại Lâm Đồng, thứ tự ưu tiên đối với người có đất thu hồi theo quy định bồi thường, hỗ trợ, tái định cư được xác định như thế nào?",
    30: "Đối với học viên lái xe hạng B1, cơ sở đào tạo phải kiểm tra những nội dung nào để xét hoàn thành khóa học?",
    31: "Cá nhân muốn được cấp lại chứng chỉ bồi dưỡng kiến thức pháp luật về giao thông đường bộ phải nộp hồ sơ ở đâu?",
    32: "Sau khi nhận đủ hồ sơ hợp lệ, cơ sở bồi dưỡng có bao lâu để xử lý yêu cầu cấp lại chứng chỉ bồi dưỡng kiến thức pháp luật về giao thông đường bộ?",
    33: "Cá nhân đề nghị cấp lại chứng chỉ bồi dưỡng kiến thức pháp luật về giao thông đường bộ có thể nhận chứng chỉ bằng cách nào?",
}
assert len(pairs) == 39
for n, (i, j, c, h, day, old) in enumerate(pairs):
    if n in [11, 24, 27, 29, 34]:
        continue
    assert len(old) == 1
    a, b = M[i], M[j]
    domain = (
        "dat_dai"
        if n in [3, 8, 9, 10, 12, 13, 17, 28]
        else "thue"
        if n in [6, 7, 14, 18]
        else "doanh_nghiep"
        if n in [4, 15, 16, 23, 25, 26]
        else "lao_dong"
    )
    name = f"{a['loai_van_ban']} {a['so_ky_hieu']} của {a['co_quan_ban_hanh']}"
    q = topics.get(n, f"Theo {name}, nội dung {h} được quy định như thế nào?")
    prior = (Date.fromisoformat(day) - timedelta(days=1)).isoformat()
    make(
        i,
        q,
        prior,
        domain,
        [old],
        f"{h} của {name} quy định như sau\n" + old[0]["content_text"],
        n in topics,
        before=True,
    )
    make(
        i,
        q,
        day,
        domain,
        [old, [c]],
        f"{h} của {name} được sửa đổi theo {b['so_ky_hieu']} từ {day}.\n"
        + c["content_text"],
        n in topics,
    )


# Each tuple specifies the supporting chunks for the original and both revisions.
def chain(root, domain, hybrid, question, summary, indices):
    ids = [root] + sorted(g[root], key=lambda j: date(M[j]["ngay_co_hieu_luc"]))
    assert len(ids) == 3
    if root == "183133":
        assert ids[2] in g[ids[1]]
    evidence = []
    texts = []
    for i, nums in zip(ids, indices, strict=True):
        parts = [chunks[i][n] for n in nums]
        assert all(
            int(c["chunk_id"].split("_")[1]) == n
            for n, c in zip(nums, parts, strict=True)
        )
        evidence.append(parts)
        texts.append(
            f"{M[i]['so_ky_hieu']} ({date(M[i]['ngay_co_hieu_luc'])})\n"
            + "\n".join(c["content_text"] for c in parts)
        )
    make(
        root,
        question,
        date(M[ids[-1]]["ngay_co_hieu_luc"]),
        domain,
        evidence,
        summary + "\n" + "\n".join(texts),
        hybrid,
        hard=True,
    )


chain(
    "183133",
    "thue",
    False,
    "Đối chiếu Điều 10 Quyết định 86/2025/QĐ-CTUBND của Quảng Ninh với hai lần sửa đổi năm 2026. Đối với đơn vị thuộc UBND tỉnh, phạm vi tài sản được quyết định bán thay đổi thế nào và các ngưỡng giá trị nào được giữ lại?",
    "Bản gốc nêu tài sản khác. Bản tháng 3 nêu rõ cả phương tiện vận chuyển. Bản tháng 6 bổ sung vật tư, vật liệu thu hồi với ngưỡng riêng 10 triệu đồng. Đối với nhóm tài sản đã quy định trước đó, các mốc 250 triệu và 50 triệu đồng vẫn được giữ.",
    [[32], [6, 10], [2, 7, 8, 9]],
)
chain(
    "183133",
    "thue",
    True,
    "Tại Quảng Ninh, từ cuối năm 2025 qua hai lần sửa đổi tháng 3 và tháng 6 năm 2026, thẩm quyền phê duyệt phương án dùng tài sản công để kinh doanh, cho thuê, liên doanh, liên kết ở đơn vị sự nghiệp công lập thay đổi ra sao? Phân biệt đơn vị thuộc UBND tỉnh với Chủ tịch UBND cấp xã.",
    "Bản gốc liệt kê cơ quan, tổ chức cấp tỉnh và Chủ tịch UBND cấp xã. Tháng 3 bổ sung đơn vị thuộc UBND tỉnh. Tháng 6 quy định riêng phạm vi của đơn vị này đối với chính mình và các đơn vị thuộc phạm vi quản lý.",
    [[41], [14], [10, 11, 12]],
)
chain(
    "183133",
    "thue",
    False,
    "So sánh khoản 1 Điều 10 Quyết định 86/2025/QĐ-CTUBND của Quảng Ninh qua bản gốc, Quyết định 17/2026 và Quyết định 44/2026. Khi bán tài sản của chính cơ quan cấp tỉnh, phương tiện vận chuyển và vật tư thu hồi được nêu rõ từ lần sửa đổi nào, với điều kiện gì?",
    "Phương tiện vận chuyển được nêu rõ từ lần sửa đổi tháng 3. Đến tháng 6 có thêm vật tư, vật liệu thu hồi trong bảo dưỡng, sửa chữa tài sản công có giá trị từ 10 triệu đồng trở lên.",
    [[29, 30], [6, 7, 8], [2, 3, 4, 6]],
)
chain(
    "183133",
    "thue",
    True,
    "Ở Quảng Ninh, với tài sản của đơn vị thuộc phạm vi quản lý của cấp xã, hãy so sánh các mốc giá trị khi Chủ tịch UBND cấp xã quyết định bán tài sản theo quy định ban đầu năm 2025 và hai lần sửa đổi năm 2026. Mốc nào dành riêng cho vật tư thu hồi?",
    "Các mốc nguyên giá 250 triệu và giá trị tính lại hoặc đánh giá lại 50 triệu đồng xuất hiện trong cả ba bản. Bản tháng 3 ghi rõ phương tiện vận chuyển. Mốc 10 triệu đồng cho vật tư, vật liệu thu hồi được bổ sung tháng 6.",
    [[29, 31], [6, 7, 9], [2, 3, 5, 6]],
)
chain(
    "183133",
    "thue",
    False,
    "Từ bản gốc Quyết định 86/2025/QĐ-CTUBND của Quảng Ninh qua hai lần sửa đổi Điều 10 và Điều 15, đơn vị thuộc UBND tỉnh được nêu tên khi nào trong thẩm quyền bán tài sản và khi nào trong thẩm quyền phê duyệt đề án cho thuê tài sản công? Nêu phạm vi sau lần sửa cuối.",
    "Đơn vị thuộc UBND tỉnh đã có thẩm quyền bán theo bản gốc. Tháng 3 bổ sung đơn vị này vào nhóm phê duyệt đề án. Tháng 6 tách riêng phạm vi phê duyệt và bổ sung quy định bán vật tư thu hồi.",
    [[32, 41], [6, 10, 14], [2, 7, 8, 9, 10, 12]],
)
chain(
    "183133",
    "thue",
    True,
    "Tại Quảng Ninh, so sánh cơ quan cấp tỉnh và đơn vị thuộc UBND tỉnh khi bán vật tư thu hồi sau sửa chữa tài sản công. Đối chiếu danh mục tài sản của từng bên ở bản năm 2025, tháng 3 và tháng 6 năm 2026 để xác định lúc nào có quy định riêng và phạm vi áp dụng của từng bên.",
    "Hai bản đầu chưa tách vật tư thu hồi thành mục riêng. Bản tháng 6 quy định mức từ 10 triệu đồng cho cả hai bên, gồm vật tư của chính mình và của đơn vị thuộc phạm vi quản lý.",
    [[29, 30, 31, 32], [6, 7, 8, 9, 10], [2, 3, 6, 7, 9]],
)
chain(
    "179258",
    "lao_dong",
    False,
    "Theo Điều 8 Thông tư 43/2025/TT-BCT, so sánh thời hạn tổ chức kiểm tra lần đầu theo bản gốc với bản sửa đổi tháng 5/2026. Lần bổ sung cuối năm 2025 quy định căn cứ nào cho kiểm tra định kỳ và có thay thế thời hạn kiểm tra lần đầu không?",
    "Thời hạn khi đủ tài liệu hợp lệ giảm từ 7 xuống 3 ngày làm việc. Khoản 6 bổ sung cuối năm 2025 quy định riêng việc kiểm tra định kỳ theo quy chuẩn kỹ thuật an toàn, không thay thế khoản 5.",
    [[75, 93], [5], [33]],
)
chain(
    "179258",
    "lao_dong",
    True,
    "Đối với trục tải mỏ dùng trong khai thác khoáng sản hầm lò, hãy đối chiếu quy định ban đầu năm 2025 và hai lần thay đổi đến tháng 5/2026 về hồ sơ kiểm tra trước vận hành và kiểm tra định kỳ. Khoản mục hồ sơ nào bị bãi bỏ và quy chuẩn nào dùng cho kiểm tra định kỳ?",
    "Trục tải mỏ thuộc danh mục kiểm tra trước vận hành. Lần bổ sung tháng 12 quy định kiểm tra định kỳ theo quy chuẩn kỹ thuật an toàn do Bộ Công Thương ban hành. Lần sửa tháng 5 bãi bỏ điểm d khoản 3 Điều 8 về biên bản nghiệm thu và giấy chứng nhận kiểm định (nếu có).",
    [[75, 76, 81, 82, 83, 84, 85, 86, 87], [5], [35]],
)

affected = {
    x["other_doc_id"]
    for x in r
    if x["doc_id"] in M
    and x["relationship"]
    in (
        "Sửa đổi, bổ sung",
        "Bãi bỏ",
        "Thay thế",
        "Tạm ngưng hiệu lực",
        "Đình chỉ thi hành",
    )
}
add_histories(changed, make, chunks, M, r, date, DOC, HY)
rng = Random(240)
rows = []
for route in (HY, DOC):
    controls = [
        x
        for x in v
        if "changed" not in x["category"]
        and x["expected_route"] == route
        and not affected.intersection(x["root_doc_ids"])
        and set(x["expected_validity"].values()) == {"CON_HIEU_LUC"}
    ]
    for level in ("easy", "medium", "hard"):
        pool = [
            x
            for x in controls
            if x["difficulty"] == level
            and (
                len(x["required_evidence_groups"]) == 1
                if level == "easy"
                else len(x["required_evidence_groups"]) >= (3 if level == "hard" else 2)
            )
        ]
        rng.shuffle(pool)
        assert len(pool) >= 20
        for x in pool[:20]:
            x["annotation_metadata"]["provenance"] = f"e2e_240.jsonl {x['sample_id']}"
            rows.append(x)
    active = [x for x in changed if x["expected_route"] == route]
    hard = [x for x in active if x["difficulty"] == "hard"]
    single = [x for x in active if len(x["reference_context_ids"]) == 1]
    multiple = [
        x for x in active if x not in hard and len(x["reference_context_ids"]) >= 2
    ]
    assert len(hard) == 20 and len(single) >= 20 and len(multiple) >= 20
    # Preserve as many pre/post pairs as possible; never choose by system performance.
    early = {x["question"] for x in single}
    rng.shuffle(multiple)
    multiple.sort(key=lambda x: x["question"] not in early)
    medium = multiple[:20]
    matched = {x["question"] for x in medium}
    rng.shuffle(single)
    single.sort(key=lambda x: x["question"] not in matched)
    easy = single[:20]
    for x in easy:
        x["difficulty"] = "easy"
    rows.extend(easy + medium + hard)
rng.shuffle(rows)
for k, x in enumerate(rows, 1):
    x["sample_id"] = f"e2e-balanced-240-{k:03}"
assert len({(x["question"], x["as_of_date"]) for x in rows}) == len(rows) == 240
counts = Counter(("changed" in x["category"], x["expected_route"]) for x in rows)
assert len(counts) == 4 and set(counts.values()) == {60}
print(counts, Counter(x["difficulty"] for x in rows))
out = DATA / "e2e_balanced_240.jsonl"
for row in rows:
    (root,) = row["root_doc_ids"]
    assert set(row["expected_validity"]) == {root}
    assert (root in g) == ("changed" in row["category"])
    assert len(row["reference_context_ids"]) == len(row["context"])
    assert all(
        group and set(group) <= set(row["reference_context_ids"])
        for group in row["required_evidence_groups"]
    )
    if row["difficulty"] == "easy":
        assert len(row["required_evidence_groups"]) == 1
    if row["difficulty"] == "hard":
        assert len(row["required_evidence_groups"]) >= 3
    if row["difficulty"] == "hard" and "changed" in row["category"]:
        assert len(set(row["reference_doc_ids"])) == 3
        assert len(row["required_evidence_groups"]) == 3
cells = Counter(
    ("changed" in x["category"], x["expected_route"], x["difficulty"]) for x in rows
)
assert len(cells) == 12 and set(cells.values()) == {20}
out.write_bytes(
    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()
)
