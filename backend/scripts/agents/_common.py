"""Khung chạy chung cho 7 script test agent (`test_<tên_agent>.py`).

Mỗi lần chạy:
  - đọc MỌI cấu hình từ `.env` qua `vnlegalagent.config.Settings` (không đọc tham số dòng lệnh);
  - ghi vào `results/agent-tests/<agent>/<model>/[<biến_thể>/]run_N/` (run dở của cùng model thì chạy tiếp, đủ rồi thì mở run mới):
        trace.jsonl   mỗi câu một dòng, ghi ngay khi xong (đứt giữa chừng vẫn còn) -> xem đang sai ở đâu
        result.json   chỉ số tổng hợp + toàn bộ bản ghi từng câu
        report.md     bảng chỉ số, TÊN MODEL theo .env, cấu hình chạy, câu lỗi
        run.log       log tiến độ
  - tập test lấy từ `dataset/agent-tests/<agent>.*` (tên tệp = tên agent theo figures/architecture.png).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

for _stream in (
    sys.stdout,
    sys.stderr,
):  # Windows: console mặc định cp1252 không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND / "scripts"))  # cho phép `from agents._common import ...`

from vnlegalagent.config import REPO_ROOT, Settings  # noqa: E402
from vnlegalagent.infrastructure.llm import build_llm_client, build_rate_limiter  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset" / "agent-tests"
RESULTS_DIR = REPO_ROOT / "results" / "agent-tests"

AGENTS: dict[str, str] = {  # tên gói/tệp -> tên hiển thị trong figures/architecture.png
    "query_planning": "Query Planning Agent",
    "legal_document_retrieval": "Legal Document Retrieval Agent",
    "hybrid_retrieval": "Hybrid Retrieval Agent",
    "legal_relationship_retrieval": "Legal Relationship Retrieval Agent",
    "legal_evidence_analysis": "Legal Evidence Analysis Agent",
    "temporal_validity_engine": "Temporal Validity Engine Agent",
    "grounded_answer": "Grounded Answer Agent",
}


COMPLETE_MARK = ".complete"


def model_slug(settings: Settings, uses_llm: bool = True) -> str:
    """Tên thư mục theo model: `nvidia_<model>`; agent không dùng LLM -> `no_llm`."""
    if not uses_llm:
        return "no_llm"
    raw = f"nvidia_{settings.llm_model}"
    return re.sub(r"[^\w.\-]+", "_", raw).strip("_") or "unknown_model"


def model_root(base: Path, settings: Settings, uses_llm: bool = True) -> Path:
    return base / model_slug(settings, uses_llm)


def pick_run_dir(parent: Path) -> tuple[Path, bool]:
    """Chọn `parent/run_N`: run mới nhất chưa có `.complete` -> chạy tiếp (True); đã đủ/chưa có -> run kế tiếp (False)."""
    runs = sorted(
        int(p.name[4:]) for p in parent.glob("run_*") if p.is_dir() and p.name[4:].isdigit()
    )
    if runs:
        last = parent / f"run_{runs[-1]}"
        if not (last / COMPLETE_MARK).exists():
            return last, True
        return parent / f"run_{runs[-1] + 1}", False
    return parent / "run_1", False


def latest_run_dir(agent: str, variant: str | None = None) -> Path | None:
    """Run mới nhất đã `.complete` của agent (mọi model, theo thời gian sửa), hoặc None."""
    pattern = f"*/{variant}/run_*" if variant else "*/run_*"
    runs = [p for p in (RESULTS_DIR / agent).glob(pattern) if (p / COMPLETE_MARK).exists()]
    return max(runs, key=lambda p: (p / COMPLETE_MARK).stat().st_mtime, default=None)


def dump(obj: Any) -> Any:
    """pydantic -> dict JSON được; để nguyên kiểu thường."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, (list, tuple)):
        return [dump(x) for x in obj]
    return obj


class AgentTest:
    """Một lượt test của một agent: cấu hình từ .env, trace từng câu, kết quả + report.md."""

    def __init__(
        self,
        agent: str,
        *,
        uses_llm: bool,
        dataset_ext: str,
        knobs: dict[str, Any] | None = None,
        settings: Settings | None = None,
        key: str = "sample_id",
        variant: str | None = None,
        dataset_path: Path | None = None,
    ) -> None:
        assert agent in AGENTS, agent
        self.agent = agent
        self.title = AGENTS[agent]
        self.uses_llm = uses_llm
        self.settings = settings or Settings()
        self.knobs = knobs or {}  # lựa chọn riêng của agent lấy từ .env, ghi vào report.md
        self.key = key
        self.dataset_path = dataset_path or DATASET_DIR / f"{agent}.{dataset_ext}"
        self.variant = variant  # một biến thể (prompt/chế độ/profile) -> thư mục con riêng
        base = model_root(RESULTS_DIR / agent, self.settings, uses_llm)  # <agent>/<model>
        self.dir, self.resumed = pick_run_dir(base / variant if variant else base)  # .../run_N
        self.started = datetime.now()
        self._t0 = time.perf_counter()
        self.prev: dict[str, dict[str, Any]] = {}
        self.dir.mkdir(parents=True, exist_ok=True)
        self._start_files()
        self.log(f"{self.title}{f' [{variant}]' if variant else ''}: bắt đầu; {self.model_line()}")

    # ------------------------------------------------------------------ cấu hình
    @property
    def limit(self) -> int | None:
        return self.settings.test_limit

    @property
    def concurrency(self) -> int:
        return self.settings.test_concurrency

    @property
    def dataset_label(self) -> str:
        """Đường dẫn tập test tính từ gốc repo (tệp ngoài repo thì để nguyên)."""
        path = self.dataset_path.resolve()
        return (path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path).as_posix()

    def model_line(self) -> str:
        s = self.settings
        if self.uses_llm:
            return f"NVIDIA, model={s.llm_model}, reasoning={s.llm_reasoning_effort}"
        return "không dùng LLM"

    def llm_factory(self):
        """Hàm dựng client LLM mới cho mỗi câu (hạn mức theo phút dùng chung), theo cấu hình NVIDIA trong .env."""
        limiter = build_rate_limiter(self.settings.limits, self.settings)
        return lambda: build_llm_client(self.settings, limiter)

    # ------------------------------------------------------------------ tệp kết quả
    def _start_files(self) -> None:
        trace, log = self.dir / "trace.jsonl", self.dir / "run.log"
        if self.resumed and trace.exists():  # lần chạy trước cùng model chưa đủ -> chạy tiếp
            for line in trace.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:  # dòng cuối bị cắt khi tiến trình chết giữa chừng
                    continue
                if rec.get("error") is None and self.key in rec:
                    self.prev[str(rec[self.key])] = rec
        # kết quả cũ bị bỏ: ghi đè các tệp; riêng trace chỉ giữ lại các câu đã xong khi resume
        for name in ("result.json", "report.md"):
            (self.dir / name).unlink(missing_ok=True)
        trace.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.prev.values()),
            encoding="utf-8",
        )
        if not self.resumed:
            log.write_text("", encoding="utf-8")

    def log(self, msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        with (self.dir / "run.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def write_case(self, record: dict[str, Any]) -> None:
        """Ghi trace một câu ngay khi xong."""
        with (self.dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------------ tập test
    def load_cases(self) -> list[dict[str, Any]]:
        """Đọc tập test `dataset/agent-tests/<agent>.jsonl|json`, cắt theo TEST_LIMIT."""
        text = self.dataset_path.read_text(encoding="utf-8")
        if self.dataset_path.suffix == ".jsonl":
            cases = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            if isinstance(data, list):
                cases = data
            else:  # tệp dạng dict: ưu tiên khóa chứa danh sách ca, tránh nhầm với danh sách phụ (vd. `dropped`)
                key = next(
                    (
                        k
                        for k in ("entries", "cases", "samples", "items")
                        if isinstance(data.get(k), list)
                    ),
                    None,
                )
                cases = data[key] if key else next(v for v in data.values() if isinstance(v, list))
        return cases[: self.limit] if self.limit else cases

    # ------------------------------------------------------------------ kết thúc
    def finish(self, summary: dict[str, Any], samples: list[dict[str, Any]]) -> Path:
        elapsed = time.perf_counter() - self._t0
        errors = [s for s in samples if s.get("error")]
        meta = {
            "agent": self.agent,
            "title": self.title,
            "started": self.started.isoformat(timespec="seconds"),
            "elapsed_seconds": round(elapsed, 1),
            "dataset": self.dataset_label,
            "llm": self.model_line(),
            "llm_provider": "nvidia" if self.uses_llm else None,
            "llm_model": self.settings.llm_model if self.uses_llm else None,
            "knobs": self.knobs,
            "n_cases": len(samples),
            "n_errors": len(errors),
        }
        (self.dir / "result.json").write_text(
            json.dumps(
                {"meta": meta, "summary": summary, "samples": samples},
                ensure_ascii=False,
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
        (self.dir / "report.md").write_text(self._report(meta, summary, errors), encoding="utf-8")
        if not errors:  # đủ và không lỗi -> lần sau cùng model sẽ mở run mới
            (self.dir / COMPLETE_MARK).write_text(
                datetime.now().isoformat(timespec="seconds"), encoding="utf-8"
            )
        self.summary = summary
        self.log(f"xong {len(samples)} câu, {len(errors)} lỗi, {elapsed:.0f}s -> {self.dir}")
        print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
        return self.dir / "result.json"

    def _report(
        self, meta: dict[str, Any], summary: dict[str, Any], errors: list[dict[str, Any]]
    ) -> str:
        script = f"backend/scripts/agents/test_{self.agent}.py"
        lines = [
            f"# {self.title}{f' [{self.variant}]' if self.variant else ''} — kết quả test",
            "",
            f"- Thời điểm chạy: {meta['started']} ({meta['elapsed_seconds']} giây)",
            f"- Model (theo .env): **{meta['llm']}**",
            f"- Tập test: `{self.dataset_label}` ({meta['n_cases']} câu, {meta['n_errors']} lỗi)",
            f"- Lệnh chạy: `python {script}`",
        ]
        if self.knobs:
            lines += [
                "- Cấu hình (.env): " + ", ".join(f"`{k}={v}`" for k, v in self.knobs.items())
            ]
        lines += ["", "## Chỉ số", "", "| chỉ số | giá trị |", "|---|---|"]
        lines += [f"| {k} | {_cell(v)} |" for k, v in _flatten(summary)]
        lines += [
            "",
            "## Tệp",
            "",
            "- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)",
            "- `result.json`: chỉ số + bản ghi từng câu",
            "- `run.log`: log tiến độ",
        ]
        if errors:
            lines += ["", f"## Câu lỗi ({len(errors)})", ""]
            lines += [
                f"- `{e.get(self.key, '?')}`: {str(e.get('error'))[:200]}" for e in errors[:15]
            ]
            if len(errors) > 15:
                lines.append(f"- … và {len(errors) - 15} câu nữa (xem trace.jsonl)")
        return "\n".join(lines) + "\n"


def _flatten(d: Any, prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    if isinstance(d, dict):
        for k, v in d.items():
            out += _flatten(v, f"{prefix}{k}." if isinstance(v, dict) else f"{prefix}{k}")
    else:
        out.append((prefix.rstrip("."), d))
    return out


def _cell(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return json.dumps(v, ensure_ascii=False)[:200]
    return str(v)


async def run_all(agent: str, variants: list[str], runner, report_name: str = "report.md") -> None:
    """Chạy TẤT CẢ biến thể của agent (mỗi biến thể một thư mục con), rồi ghi bảng so sánh `report_name` ở thư mục model.

    `runner(variant)` chạy một biến thể và trả AgentTest đã finish(). Cấu hình tốt nhất cho e2e đặt trong .env
    (các biến *_PROMPT / *_MODE / *_PROFILE...), không ảnh hưởng tập biến thể được test ở đây.
    """
    import inspect

    done: dict[str, AgentTest] = {}
    for v in variants:
        res = runner(v)
        done[v] = await res if inspect.isawaitable(res) else res
    first = next(iter(done.values()))
    root = (
        first.dir.parent.parent
    )  # results/agent-tests/<agent>/<model>  (dir = root/<biến_thể>/run_N)
    flat = {v: dict(_flatten(t.summary)) for v, t in done.items()}
    keys = [k for k in dict.fromkeys(k for f in flat.values() for k in f) if "confusion" not in k][
        :60
    ]
    lines = [
        f"# {AGENTS[agent]} — so sánh các biến thể",
        "",
        f"- Model (theo .env): **{first.model_line()}**",
        f"- Tập test: `{first.dataset_label}`",
        "- Biến thể đã chạy: "
        + ", ".join(
            f"[{v}]({Path(os.path.relpath(done[v].dir, root)).as_posix()}/report.md)"
            for v in variants
        ),
        "- Biến thể dùng cho e2e do .env quyết định, không phải do lần test này.",
        "",
        "| chỉ số | " + " | ".join(variants) + " |",
        "|---|" + "---|" * len(variants),
    ]
    lines += [
        f"| {k} | " + " | ".join(_cell(flat[v].get(k, "")) for v in variants) + " |" for k in keys
    ]
    text = "\n".join(lines) + "\n"
    (root / report_name).write_text(text, encoding="utf-8")
    print(text)
