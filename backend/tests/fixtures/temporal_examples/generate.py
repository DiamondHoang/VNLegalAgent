"""Sinh `examples.json` và `synthetic.jsonl` từ `examples.py` (chạy: python generate.py)."""

from __future__ import annotations

import json
from pathlib import Path

try:
    from .examples import build_examples, requests_for
except ImportError:  # chạy trực tiếp: python generate.py
    from examples import build_examples, requests_for  # type: ignore[no-redef]

HERE = Path(__file__).parent
REPO_ROOT = HERE.parents[3]


def render() -> tuple[str, str]:
    examples = build_examples()
    pretty = json.dumps(examples, ensure_ascii=False, indent=2) + "\n"
    lines = []
    for ex in examples:
        for request, case in requests_for(ex):
            lines.append(
                json.dumps(
                    {
                        "sample_id": f"synthetic-{ex['name']}-{case['as_of']}",
                        "synthetic": True,
                        "example": ex["name"],
                        "description": ex["description"],
                        "request": request,
                        "expected": case,
                    },
                    ensure_ascii=False,
                )
            )
    return pretty, "\n".join(lines) + "\n"


if __name__ == "__main__":
    pretty, jsonl = render()
    (HERE / "examples.json").write_text(pretty, encoding="utf-8")
    (HERE / "synthetic.jsonl").write_text(jsonl, encoding="utf-8")
    print("đã ghi examples.json và synthetic.jsonl")
