"""Dựng lại tập query planning CŨ (120 hybrid tình huống viết tay + 120 document hỏi 1 trường metadata).

dataset/agent-tests/query_planning.jsonl nay là bản sao của bộ e2e, nên script ghi ra tệp riêng để không đè.
"""
import json, random, re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from qp_hybrid_v2 import H

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "dataset" / "agent-tests" / "query_planning_v2.jsonl"
rnd = random.Random(20261127)

KW = {
    "thue": r"thuế|hóa đơn|phí|lệ phí",
    "lao_dong": r"lao động|việc làm|tiền lương|bảo hiểm xã hội",
    "moi_truong": r"môi trường|chất thải|khoáng sản|biến đổi khí hậu",
    "dat_dai": r"đất đai|bồi thường|tái định cư|giá đất|thu hồi đất",
    "xu_phat_hanh_chinh": r"xử phạt|vi phạm hành chính",
    "doanh_nghiep": r"doanh nghiệp|hợp tác xã|đăng ký kinh doanh",
}
LOAI = ["Nghị định", "Thông tư", "Luật", "Quyết định", "Nghị quyết"]

m = pd.read_parquet(ROOT / "data" / "cleaned" / "metadata.parquet")
m = m[m.loai_van_ban.isin(LOAI)]
m = m[m.so_ky_hieu.notna() & m.ngay_ban_hanh.notna() & m.nguoi_ky.notna() & m.co_quan_ban_hanh.notna()
      & m.ngay_co_hieu_luc.notna() & m.chuc_danh.notna()].copy()
m = m[m.so_ky_hieu.str.fullmatch(r"\d+/\d{4}/\w+(-\w+)*")]
m = m[m.tinh_trang_hieu_luc.isin(["Còn hiệu lực", "Hết hiệu lực toàn bộ", "Hết hiệu lực một phần", "Chưa có hiệu lực"])]


def subject(r):
    t = r.title.strip()
    t = re.sub(rf"^{r.loai_van_ban}\s+(số\s+)?{re.escape(r.so_ky_hieu)}\s*", "", t, flags=re.I)
    return t.rstrip(" .;,")


def vn_date(s):
    d, mo, y = s.split("/")
    return f"{int(d)}/{int(mo)}/{y}"


def refs(r):
    """-> list[(ref_text, with_org, kind)]"""
    L, so, org = r.loai_van_ban, r.so_ky_hieu, r.co_quan_ban_hanh
    out = [(f"{L} {so}", False, "so"), (f"{L} số {so}", False, "so"),
           (f"{L} {so} của {org}", True, "so_org")]
    sub = subject(r)
    if 15 <= len(sub) <= 85 and not sub.lower().startswith(("sửa đổi", "bãi bỏ")):
        s0 = sub[0].lower() + sub[1:]
        out.append((f"{L} {s0} ({so})", False, "title"))
        out.append((f"{L} {s0} của {org}", True, "title_org"))
    return out


T = {
    "ngay_ban_hanh": [
        "{r} ban hành ngày nào vậy?", "Cho mình hỏi {r} được ban hành vào ngày nào?",
        "{r} ký ban hành ngày bao nhiêu ạ?", "Ngày ban hành của {r} là ngày nào?",
    ],
    "ngay_co_hieu_luc": [
        "{r} bắt đầu có hiệu lực từ ngày nào?", "Cho tôi hỏi {r} có hiệu lực thi hành từ khi nào?",
        "{r} áp dụng từ ngày nào vậy bạn?", "Ngày có hiệu lực của {r} là khi nào?",
    ],
    "nguoi_ky": [
        "{r} do ai ký vậy?", "Ai là người ký {r}?", "Cho mình hỏi người ký {r} là ai?",
        "{r} là ai ký ban hành ạ?",
    ],
    "chuc_danh": [
        "Người ký {r} giữ chức vụ gì?", "{r} được ký bởi người có chức danh gì?",
        "Cho tôi hỏi chức danh của người ký {r} là gì?",
    ],
    "co_quan_ban_hanh": [
        "{r} do cơ quan nào ban hành?", "Cơ quan nào ban hành {r} vậy?",
        "Cho mình hỏi {r} là của cơ quan nào ban hành?",
    ],
    "tinh_trang_hieu_luc": [
        "{r} hiện còn hiệu lực không?", "Cho tôi hỏi {r} bây giờ còn hiệu lực hay hết rồi?",
        "{r} đến nay có còn áp dụng được không?", "Tình trạng hiệu lực của {r} hiện nay thế nào?",
    ],
    "linh_vuc": [
        "{r} thuộc lĩnh vực nào?", "Cho mình hỏi {r} nằm trong lĩnh vực gì?",
    ],
    "nganh": [
        "{r} thuộc ngành nào quản lý?", "Cho tôi hỏi {r} thuộc ngành nào vậy?",
    ],
}
FIELDS = list(T)
W = {"ngay_ban_hanh": 3, "ngay_co_hieu_luc": 3, "nguoi_ky": 3, "chuc_danh": 1, "co_quan_ban_hanh": 2,
     "tinh_trang_hieu_luc": 3, "linh_vuc": 1, "nganh": 1}


def pick_field(r):
    def usable(f):
        if f == "linh_vuc":
            return not pd.isna(r.linh_vuc) and r.linh_vuc != "Chưa phân loại"
        if f == "nganh":
            return not pd.isna(r.nganh)
        return True
    ok = [f for f in FIELDS if usable(f)]
    return rnd.choices(ok, [W[f] for f in ok])[0]


def as_of(r):
    lo = pd.to_datetime(r.ngay_ban_hanh, format="%d/%m/%Y")
    hi = pd.Timestamp("2026-11-26")
    if lo >= hi:
        return hi.strftime("%Y-%m-%d")
    d = lo + (hi - lo) * rnd.random()
    return d.strftime("%Y-%m-%d")


docs = []
for dom, pat in KW.items():
    s = m[m.title.str.contains(pat, case=False, regex=True)].drop_duplicates("so_ky_hieu")
    cen = s[s.pham_vi == "Trung ương"]
    loc = s[s.pham_vi != "Trung ương"]
    nc = min(len(cen), 10)
    pick = pd.concat([cen.sample(nc, random_state=1), loc.sample(20 - nc, random_state=2)])
    pick = pick.sample(frac=1, random_state=3)
    for _, r in pick.iterrows():
        docs.append((dom, r))
assert len(docs) == 120, len(docs)

rows = []
for i, (dom, r) in enumerate(docs):
    field = pick_field(r)
    cands = refs(r)
    local = r.pham_vi != "Trung ương"
    if local and field == "co_quan_ban_hanh":  # số hiệu địa phương trùng giữa các tỉnh
        field = "ngay_ban_hanh"
    if local:  # văn bản địa phương luôn nêu cơ quan để câu hỏi xác định duy nhất
        cands = [c for c in cands if c[1]]
    elif field == "co_quan_ban_hanh":  # không lộ đáp án trong câu hỏi
        cands = [c for c in cands if not c[1]]
    if field == "tinh_trang_hieu_luc" and rnd.random() < 0.4:
        pass
    ref, _, kind = rnd.choice(cands)
    q = rnd.choice(T[field]).format(r=ref)
    q = q[0].upper() + q[1:]
    if field == "tinh_trang_hieu_luc":
        d = as_of(r)
        if rnd.random() < 0.6:
            q = f"Tính đến ngày {vn_date(pd.Timestamp(d).strftime('%d/%m/%Y'))}, " + (q[0].lower() + q[1:] if q.startswith("Cho") else q)
    else:
        d = as_of(r)
    diff = "easy" if kind in ("so", "so_org") else ("medium" if "org" in kind else "hard")
    if kind == "title" and r.pham_vi != "Trung ương":
        diff = "hard"
    rows.append({
        "sample_id": f"{dom}-qp2-d{i % 20 + 1:03d}" if False else None,
        "question": q, "as_of_date": d, "difficulty": diff, "category": "metadata", "domain": dom,
        "expected_route": "LEGAL_DOCUMENT_RETRIEVAL", "target_doc_id": r.id,
        "target_field": field, "target_so_ky_hieu": r.so_ky_hieu,
    })

hyb = []
for dom, d, diff, q in H:
    hyb.append({"sample_id": None, "question": q, "as_of_date": d, "difficulty": diff,
                "category": "tinh_huong", "domain": dom, "expected_route": "HYBRID_RETRIEVAL"})
assert len(hyb) == 120, len(hyb)

allr = hyb + rows
rnd.shuffle(allr)
cnt = {}
for r in allr:
    k = (r["domain"], r["expected_route"])
    cnt[k] = cnt.get(k, 0) + 1
    tag = "hyb" if r["expected_route"] == "HYBRID_RETRIEVAL" else "doc"
    r["sample_id"] = f"{r['domain']}-qp2-{tag}-{cnt[k]:03d}"
assert len({r["question"] for r in allr}) == 240
with OUT.open("w", encoding="utf8", newline="\n") as f:
    for r in allr:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("ok", len(allr))
