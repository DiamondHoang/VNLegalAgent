"""Chấm TAY (Claude, tuần tự, không agent) Answer Correctness theo công thức RAGAS 0.4.4 trên 6 hệ thống.

Quy trình mỗi câu (đúng RAGAS):
  Correctness = 0.75 * F1 + 0.25 * cosine(bge-m3 local) ; F1 = 2PR/(P+R), P = TP/(TP+FP), R = TP/(TP+FN),
    TP/FP/FN: tách answer và ground truth thành statement đầy đủ (không đại từ), phân loại theo CorrectnessClassifier của RAGAS.
Câu failed/không có answer: 0 điểm (như bản RAGAS).

Lệnh (chạy bằng .venv gốc):
  claude_grading.py status
  claude_grading.py emb                      # tính sẵn cosine bge-m3 cho mọi câu (cache _cosine.json)
  claude_grading.py next <hệ thống> [n=5]    # in phiếu chấm n câu chưa chấm (và tự ghi 0 điểm cho câu failed)
  claude_grading.py add                      # đọc stdin: mỗi dòng JSON {"c","tp","fp","fn","n":"ghi chú"}
  claude_grading.py summary                  # bảng điểm trung bình -> results/grading/claude/summary.md
Hệ thống: bm25 naive hybrid agentic graph e2e. Kết quả: results/grading/claude/<nhãn>.jsonl (chạy lại tiếp tục từ câu chưa chấm).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "grading" / "claude"
RUN = os.environ.get("RUN", "run_1")  # chọn lượt chạy (mặc định run_1; RUN=run_N để chấm lượt khác)
M = "nvidia_nvidia_nemotron-3.5-lightning-30b-a3b"
SYSTEMS = {
    "bm25": f"results/bm25/{M}/{RUN}",
    "naive": f"results/naive_rag/{M}/{RUN}",
    "hybrid": f"results/hybrid_rag/{M}/{RUN}",
    "agentic": f"results/agentic_rag/{M}/{RUN}",
    "graph": f"results/agentic_rag_graph/{M}/{RUN}",
    "e2e": f"results/e2e/e2e_240/{M}/{RUN}",
}
COS = OUT / ("_cosine.json" if RUN == "run_1" else f"_cosine_{RUN}.json")


def label(k: str) -> str:
    return "__".join((REPO / SYSTEMS[k]).relative_to(REPO / "results").parts)


def out_file(k: str) -> Path:
    return OUT / f"{label(k)}.jsonl"


def load_done(k: str) -> dict[str, dict]:
    f = out_file(k)
    rows: dict[str, dict] = {}
    if f.exists():
        for x in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                continue
            rows[r["case_id"]] = r
    return rows


def load_cases(k: str) -> list[dict]:
    return [
        json.loads(f.read_text(encoding="utf-8"))
        for f in sorted((REPO / SYSTEMS[k]).glob("*/final.json"))
    ]


def usable(d: dict) -> bool:
    return d["status"] == "succeeded" and bool(d.get("answer"))


def append(k: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with out_file(k).open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_zeros(k: str, cases: list[dict], done: dict) -> int:
    z = [
        {"case_id": d["case_id"], "correctness": 0.0, "zero_reason": d["status"]}
        for d in cases
        if not usable(d) and d["case_id"] not in done
    ]
    if z:
        append(k, z)
        for r in z:
            done[r["case_id"]] = r
    return len(z)


class Bge:
    """bge-m3 int8 ONNX chạy local (dùng lại OnnxEmbedder của repo, nạp theo đường dẫn tệp để khỏi kéo cả package)."""

    def __init__(self) -> None:
        f = REPO / "backend/src/vnlegalagent/infrastructure/embedding/onnx_embedder.py"
        spec = importlib.util.spec_from_file_location("onnx_embedder", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        self._e = m.OnnxEmbedder(REPO / "data/models/bge-m3-smoke")

    def embed_documents(self, texts):
        return self._e._embed_sync(list(texts))


_TAG = re.compile(r"<[^>]+>")


def compact(t: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\s*\n\s*", " ⏎ ", _TAG.sub(" ", t))).strip()


def cmd_status() -> None:
    for k in SYSTEMS:
        cases = load_cases(k)
        done = load_done(k)
        pend = sum(1 for d in cases if usable(d) and d["case_id"] not in done)
        print(f"{k:8s} tổng {len(cases)} | đã chấm {len(done)} | còn {pend} câu có answer cần chấm")


def cmd_emb() -> None:
    import numpy as np

    emb = Bge()
    cache = json.loads(COS.read_text(encoding="utf-8")) if COS.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    B = 8  # số câu mỗi lô (16 văn bản/lần nhúng)
    for k in SYSTEMS:
        c = cache.setdefault(k, {})
        todo = [d for d in load_cases(k) if usable(d) and d["case_id"] not in c]
        total = len(todo) + len(c)
        for i in range(0, len(todo), B):
            chunk = todo[i : i + B]
            vecs = emb.embed_documents([t for d in chunk for t in (d["answer"], d["ground_truth"])])
            for j, d in enumerate(chunk):
                a, b = np.array(vecs[2 * j]), np.array(vecs[2 * j + 1])
                c[d["case_id"]] = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
            COS.write_text(
                json.dumps(cache), encoding="utf-8"
            )  # lưu sau mỗi lô: dừng giữa chừng vẫn giữ được
            print(f"[{k}] cosine {len(c)}/{total}", flush=True)
        print(f"[{k}] xong {len(c)}", flush=True)


def cmd_next(k: str, n: int, noctx: bool = False) -> None:
    meta = json.loads((REPO / "results/grading/claude/doc_meta.json").read_text(encoding="utf-8"))
    cases, done = load_cases(k), load_done(k)
    z = write_zeros(k, cases, done)
    pend = [d for d in cases if usable(d) and d["case_id"] not in done]
    print(
        f"## {k}: đã chấm {len(done)}/{len(cases)} (vừa ghi {z} câu 0 điểm) | còn {len(pend)}; in {min(n, len(pend))} câu\n"
    )
    for d in pend[:n]:
        asof = d["as_of_date"]
        print(
            f"### {d['case_id']} | as_of={asof}\nQ: {d['question']}\nGT: {compact(d['ground_truth'])}\nANS: {compact(d['answer'])}"
        )
        if noctx:  # chỉ chấm Correctness: không in contexts
            print()
            continue
        seen: dict[str, int] = {}
        ctxs = d.get("retrieved_contexts") or []
        print(f"CTX ({len(ctxs)}):" if ctxs else "CTX: (không có ngữ cảnh)")
        for i, c in enumerate(ctxs):
            m = meta.get(c["doc_id"])
            text = compact(c["text"])
            if text in seen and c["doc_id"] == seen[text]:
                print(f"[{i}] (trùng một đoạn trước)")
                continue
            seen[text] = c["doc_id"]
            h = ""
            if m:
                frm, to = m["ngay_co_hieu_luc"], m["ngay_het_hieu_luc"]
                st = (
                    "chưa có hiệu lực"
                    if frm and asof < frm
                    else ("hết hiệu lực" if to and asof >= to else "còn hiệu lực")
                )
                h = f"{m['so_ky_hieu']}; hiệu lực từ {frm or 'không rõ'}{'; hết từ ' + to if to else ''}; tại {asof}: {st}"
            print(f"[{i}] <{h}> {text}")
        print()


def fbeta(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if p == 0 and r == 0 else 2 * p * r / (p + r)


def cmd_add() -> None:
    cache = json.loads(COS.read_text(encoding="utf-8")) if COS.exists() else {}
    by_case = {}
    for k in SYSTEMS:
        for d in load_cases(k):
            by_case.setdefault(d["case_id"], {})[k] = d
    sysname = None
    batch: list[dict] = []
    for line in sys.stdin.read().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        j = json.loads(line)
        batch.append(j)
    # đầu vào có thể kèm dòng {"sys": "bm25"} để chỉ hệ thống; mặc định lấy từ trường "s" của từng dòng
    n_ok = 0
    per_sys: dict[str, list[dict]] = {}
    for j in batch:
        if "sys" in j and "c" not in j:
            sysname = j["sys"]
            continue
        k = j.get("s") or sysname
        assert k in SYSTEMS, f"thiếu hệ thống cho {j}"
        d = next(x for x in load_cases(k) if x["case_id"] == j["c"])
        tp, fp, fn = int(j["tp"]), int(j["fp"]), int(j["fn"])
        f1 = 1.0 if tp + fp + fn == 0 else fbeta(tp, fp, fn)
        cos = cache.get(k, {}).get(j["c"])
        if cos is None:
            raise SystemExit(f"chưa có cosine cho {k}/{j['c']}: chạy `emb` trước")
        r = {
            "case_id": j["c"],
            "correctness": 0.75 * f1 + 0.25 * cos,
            "f1": f1,
            "cos": cos,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        if j.get("n"):
            r["note"] = j["n"]
        per_sys.setdefault(k, []).append(r)
        n_ok += 1
    for k, rows in per_sys.items():
        done = load_done(k)
        rows = [r for r in rows if r["case_id"] not in done]  # không ghi trùng
        append(k, rows)
        print(f"{k}: ghi {len(rows)} câu")
    print(f"tổng {n_ok} phán định")


def cmd_summary() -> None:
    lines = []
    for k in SYSTEMS:
        res = list(load_done(k).values())
        c = [r["correctness"] for r in res if r["correctness"] is not None]
        cs = f"{sum(c) / len(c):.3f} (n={len(c)})" if c else "–"
        lines.append(f"| {k} | {len(res)} | {cs} |")
    txt = (
        "Judge: Claude (chấm tay, công thức RAGAS 0.4.4)\n\n| Hệ thống | n | Correctness |\n|---|---|---|\n"
        + "\n".join(lines)
        + "\n"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("summary.md" if RUN == "run_1" else f"summary_{RUN}.md")).write_text(
        txt, encoding="utf-8"
    )
    print(txt)


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "status"
    if c == "status":
        cmd_status()
    elif c == "emb":
        cmd_emb()
    elif c == "next":
        cmd_next(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5, "--noctx" in sys.argv)
    elif c == "add":
        cmd_add()
    elif c == "summary":
        cmd_summary()
    else:
        raise SystemExit(__doc__)
