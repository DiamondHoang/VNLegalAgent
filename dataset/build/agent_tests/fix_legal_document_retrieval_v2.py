"""Viết lại câu hỏi bộ legal_document_retrieval.json (84 câu) cho tự nhiên + vá kỳ vọng. Kỳ vọng về doc/tool giữ nguyên
trừ nhóm E (ghép lại 14 văn bản cũ + 14 văn bản mới, mỗi văn bản một lần) và vài câu nhóm D (tránh giá trị người ký lạ)."""
import html, json, random, re, sys, unicodedata
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
P = ROOT / "dataset" / "agent-tests" / "legal_document_retrieval.json"
rnd = random.Random(20261127)
m = pd.read_parquet(ROOT / "data" / "cleaned" / "metadata.parquet").set_index("id")
cont = pd.read_parquet(ROOT / "data" / "cleaned" / "content.parquet").set_index("id").content_html
SRC = ROOT / "dataset" / "build" / "agent_tests" / "backup" / "legal_document_retrieval_v2_orig.json"  # đầu vào: bản gốc (chạy lại được)
data = json.loads(SRC.read_text(encoding="utf8"))
E = {e["id"]: e for e in data["entries"]}
titles = m.title.tolist()


def fold(s):
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()


ftitles = [fold(t) for t in titles]


def ref(i):
    r = m.loc[i]
    return f"{r.loai_van_ban} {r.so_ky_hieu}"


def pick(seq, k):
    return seq[k % len(seq)]


# ---------- A: số hiệu (tự nhiên) + cụm tiêu đề đầy đủ (giữ nguyên chữ để EXACT)
def phrase(i):
    t = re.sub(r"\s+", " ", m.loc[i, "title"]).strip()
    t = re.sub(r"^(Thông tư liên tịch|Thông tư|Nghị định|Nghị quyết|Quyết định|Luật|Pháp lệnh)( số)?\s+\S+/\S+\s+", "", t)  # bỏ "Thông tư số 11/2026/TT-BYT"
    t = re.sub(r"^(Quy định|Về việc|Về|Hướng dẫn|Công bố)\s+", "", t)
    for L in (70, 100, 130, 170, 400):
        if len(t) <= L:
            cand = t.rstrip(",.;- ")
        else:
            cut = t[:L]
            cand = cut[: cut.rfind(" ")].rstrip(",.;- ")
        if sum(cand in x for x in titles) == 1:
            return cand
    # tiêu đề sau khi bỏ số hiệu trùng với văn bản khác -> giữ cả "Thông tư số X/..." ở đầu
    full = re.sub(r"\s+", " ", m.loc[i, "title"]).strip()
    for L in (90, 130, 170, 400):
        cand = full if len(full) <= L else full[:L][: full[:L].rfind(" ")].rstrip(",.;- ")
        if sum(cand in x for x in titles) == 1:
            return cand
    raise SystemExit(f"không có cụm duy nhất cho {i}")


def unique_exact(p, i):
    hits = [k for k, t in zip(m.index, titles) if p in t]
    return hits == [i]


def unique_folded(p, i):
    fp = fold(p)
    hits = [k for k, t in zip(m.index, ftitles) if fp in t]
    exact_hits = [k for k, t in zip(m.index, titles) if fp in t]
    return hits == [i] and not exact_hits


NUM_FORMS = ["Tìm giúp mình {r}.", "Cho tôi xem văn bản {r}.", "{r} là văn bản nào vậy?", "Mình cần tra {r}.", "Tìm {r}."]
n = 0
for e in data["entries"]:
    if e["group"] != "A_tra_tai_lieu":
        continue
    i = e["expect_doc_ids"][0]
    if "expect_rung" in e:
        p = phrase(i)
        assert unique_exact(p, i), (e["id"], p)
        e["question"] = p
    else:
        e["question"] = pick(NUM_FORMS, n).format(r=ref(i))
        n += 1

# ---------- B: không dấu (FOLDED) + gõ sai (SIMILARITY)
def typo(p, seed):
    r = random.Random(seed)
    words = p.split(" ")
    idx = [k for k, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    for k in r.sample(idx, min(2, len(idx))):
        w = words[k]
        j = r.randrange(1, len(w) - 1)
        op = r.choice(["del", "swap", "dup"])
        w = w[:j] + w[j + 1:] if op == "del" else (w[:j - 1] + w[j] + w[j - 1] + w[j + 1:] if op == "swap" else w[:j] + w[j] + w[j:])
        words[k] = w
    return " ".join(words)


def short_phrase(i, n=46):
    # đầu tiêu đề kèm số hiệu: đủ đặc trưng để tìm gần đúng ra đúng 1 văn bản dù gõ sai chữ
    t = re.sub(r"\s+", " ", m.loc[i, "title"]).strip()
    cut = t[:n]
    return cut[: cut.rfind(" ")].rstrip(",.;- ") if len(t) > n else t


KEEP_SIM = {"v2_B_tieu_de_mo_rong_08", "v2_B_tieu_de_mo_rong_09", "v2_B_tieu_de_mo_rong_10",
            "v2_B_tieu_de_mo_rong_11", "v2_B_tieu_de_mo_rong_12", "v2_B_tieu_de_mo_rong_13", "v2_B_tieu_de_mo_rong_14"}  # câu gõ sai gốc đã qua kiểm tra trên DB


async def pick_similarity(items):
    sys.path.insert(0, str(ROOT / "backend" / "src"))
    from vnlegalagent.agents.legal_document_retrieval.title_ladder import search_title
    from vnlegalagent.config import Settings
    from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool
    st = Settings()
    pool = await create_pool(st.postgres_dsn)
    store = PostgresStore(pool)
    out = {}
    for eid, i in items:
        if eid in KEEP_SIM:
            out[eid] = E[eid]["question"]
            continue
        t = re.sub(r"\s+", " ", m.loc[i, "title"]).strip()
        found = None
        for n in (30, 40, 55, 75):
            base = t[:n][: t[:n].rfind(" ")].rstrip(",.;- ")
            for seed in range(40):
                q = typo(base, f"{eid}-{n}-{seed}")
                if q == base or q in titles:
                    continue
                r = await search_title(store, q)
                if str(r.strategy).endswith("SIMILARITY") and [d.id for d in r.documents] == [i]:
                    found = q
                    break
            if found:
                break
        if not found:
            raise SystemExit(f"không tìm được câu SIMILARITY duy nhất cho {eid}")
        out[eid] = found
    await pool.close()
    return out


import asyncio
SIM = asyncio.run(pick_similarity([(e["id"], e["expect_doc_ids"][0]) for e in data["entries"]
                                   if e["group"] == "B_tieu_de_mo_rong" and e["expect_rung"] == "SIMILARITY"]))

for e in data["entries"]:
    if e["group"] != "B_tieu_de_mo_rong":
        continue
    i = e["expect_doc_ids"][0]
    p = phrase(i)
    if e["expect_rung"] == "FOLDED":
        # cụm không dấu; nếu bị trùng thì kéo dài thêm
        t = re.sub(r"\s+", " ", m.loc[i, "title"])
        body = t[t.find(p):]
        for L in (len(p), 80, 100, 130):
            q = fold(body[:L].rstrip(",.;- "))
            if unique_folded(q, i):
                break
        else:
            raise SystemExit(f"không tìm được cụm FOLDED duy nhất {e['id']}")
        e["question"] = q
    else:
        e["question"] = SIM[e["id"]]

# ---------- C: lọc metadata
LOAI_NOUN = {"Thông tư": "thông tư", "Nghị quyết": "nghị quyết", "Quyết định": "quyết định", "Pháp lệnh": "pháp lệnh"}


def c_question(f, k):
    # Giá trị lọc phải khớp từng chữ với kho (bộ chấm so sánh nguyên văn) -> luôn đặt trong dấu “…”, giữ nguyên hoa/thường.
    q = lambda v: f"“{v}”"
    noun = LOAI_NOUN.get(f.get("loai_van_ban"), "văn bản")
    conds = []
    if "nguoi_ky" in f: conds.append(f"có người ký là {q(f['nguoi_ky'])}")
    if "co_quan_ban_hanh" in f: conds.append(f"do {q(f['co_quan_ban_hanh'])} ban hành")
    if "chuc_danh" in f: conds.append(f"có chức danh người ký là {q(f['chuc_danh'])}")
    if "pham_vi" in f: conds.append(f"có phạm vi là {q(f['pham_vi'])}")
    if "nganh" in f: conds.append(f"thuộc ngành {q(f['nganh'])}")
    if "linh_vuc" in f: conds.append(f"thuộc lĩnh vực {q(f['linh_vuc'])}")
    if "tinh_trang_hieu_luc" in f: conds.append(f"có tình trạng hiệu lực là {q(f['tinh_trang_hieu_luc'])}")
    body = " và ".join(conds) if len(conds) < 3 else ", ".join(conds)
    forms = [f"Cho mình danh sách các {noun} {body}.", f"Có những {noun} nào {body}?",
             f"Liệt kê giúp tôi các {noun} {body}, kèm số hiệu và tên.", f"Tìm các {noun} {body}."]
    return forms[k % 4]


k = 0
for e in data["entries"]:
    if e["group"] == "C_loc_metadata":
        e["question"] = c_question(e["expect_filters"], k)
        k += 1

# ---------- D: tránh giá trị người ký lạ ("Đang cập nhật", có kèm chức danh)
def clean_signer(i):
    s = str(m.loc[i, "nguoi_ky"])
    return s != "Đang cập nhật" and not re.match(r"^(Thứ trưởng|Đại tướng|Bộ trưởng|Thượng tướng|Trung tướng|Chủ tịch|Phó)", s)


def iso(d):
    return "-".join(reversed(d.split("/")))


D = [e for e in data["entries"] if e["group"] == "D_metadata_nhieu_van_ban"]
DF1 = ["Cho mình hỏi {a} và {b} do ai ký và của cơ quan nào ban hành?", "{a} với {b} lần lượt do ai ký, cơ quan nào ban hành vậy?"]
DF2 = ["Cho tôi biết {a} và {b} thuộc loại văn bản nào, ban hành ngày nào?", "{a} và {b} ban hành vào ngày nào, loại văn bản gì?"]
for k, e in enumerate(D):
    ids = e["expect_doc_ids"]
    use_person = all(clean_signer(i) for i in ids) and "nguoi_ky" in next(iter(e["expect_metadata"].values()))
    a, b = (ref(i) for i in ids)
    if use_person:
        e["question"] = DF1[k % 2].format(a=a, b=b)
        e["expect_metadata"] = {i: {"nguoi_ky": m.loc[i, "nguoi_ky"], "co_quan_ban_hanh": m.loc[i, "co_quan_ban_hanh"]} for i in ids}
    else:
        e["question"] = DF2[k % 2].format(a=a, b=b)
        e["expect_metadata"] = {i: {"loai_van_ban": m.loc[i, "loai_van_ban"], "ngay_ban_hanh": iso(m.loc[i, "ngay_ban_hanh"])} for i in ids}

# ---------- E: 14 văn bản đã kiểm chứng + 14 văn bản mới, mỗi văn bản đúng một lần
known = [(x["doc_id"], x["dieu"]) for e in data["entries"] if e["group"] == "E_nhieu_dieu" for x in e["expect_chunks"]]
known = list(dict.fromkeys(known))
assert len(known) == 14, len(known)
dids = list(dict.fromkeys(i for e in D for i in e["expect_doc_ids"]))
new_docs = [i for i in dids if i not in {d for d, _ in known}]
assert len(new_docs) == 14, len(new_docs)


def dieu_of(i):
    t = html.unescape(re.sub(r"<[^>]+>", "\n", cont[i]))
    nums = sorted({int(x) for x in re.findall(r"(?m)^\s*Điều\s+(\d+)\s*[.:]", t)})
    nums = [x for x in nums if x <= 40] or nums
    assert nums, i
    return f"Điều {rnd.choice(nums[: max(3, len(nums) // 2)])}"


new = [(i, dieu_of(i)) for i in new_docs]
rnd.shuffle(new)
rnd.shuffle(known)
EF = ["Cho mình xem {x1} của {a} và {x2} của {b}.", "Trích giúp tôi {x1} của {a}, cùng {x2} của {b}.", "Nội dung {x1} của {a} và {x2} của {b} là gì?"]
ents = [e for e in data["entries"] if e["group"] == "E_nhieu_dieu"]
for k, e in enumerate(ents):
    (i1, d1), (i2, d2) = (known[k], new[k]) if k % 2 == 0 else (new[k], known[k])
    e["expect_doc_ids"] = [i1, i2]
    e["expected_tools"] = ["find_documents", "find_documents", "get_chunks_by_document", "get_chunks_by_document"]
    e["expect_chunks"] = [{"doc_id": i1, "dieu": d1}, {"doc_id": i2, "dieu": d2}]
    e["question"] = EF[k % 3].format(x1=d1, a=ref(i1), x2=d2, b=ref(i2))

# ---------- F
FF = ["Cho mình xem {x} của {a}. Ngoài ra trong {b} có đoạn nào nhắc đến {kw} không?",
      "Trích giúp tôi {x} của {a}, đồng thời tìm đoạn trong {b} có nhắc đến {kw}.",
      "{x} của {a} nói gì? Với lại {b} có chỗ nào đề cập {kw} không?"]
for k, e in enumerate(x for x in data["entries"] if x["group"] == "F_dieu_va_tu_khoa"):
    c1, c2 = e["expect_chunks"]
    e["question"] = FF[k % 3].format(x=c1["dieu"], a=ref(c1["doc_id"]), b=ref(c2["doc_id"]), kw=c2["keyword"])

data["version"] = 3
P.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("ok")
