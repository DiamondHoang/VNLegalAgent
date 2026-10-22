"""Bản render trong src phải khớp từng byte với bản đã dùng lúc đo.

Con số +4.792 của arm ``R0_prefixed`` đo trên đúng chuỗi mà
``experiments/hierarchy_prefix/variants.py`` sinh ra. Hai bản cùng tồn tại vì
thí nghiệm cố ý không phụ thuộc vào gói ứng dụng — nhưng hai bản sao thì trôi
ra xa nhau, và lần này trôi nghĩa là con số đo được không còn nói về thứ đang
chạy nữa, mà chẳng có gì báo.

Nên so trực tiếp, trên dữ liệu thật, thay vì tin rằng chúng giống nhau.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from vnlegalagent.retrieval.semantic.hierarchy_text import render

from tests.unit.retrieval.fakes import load_chunks

EXPERIMENT = (
    Path(__file__).resolve().parents[4]
    / "experiments" / "hierarchy_prefix" / "variants.py"
)


def load_experiment_render():
    spec = importlib.util.spec_from_file_location("_variants", EXPERIMENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render


@unittest.skipUnless(EXPERIMENT.is_file(), f"cần {EXPERIMENT}")
class RenderMatchesTheMeasuredDefinitionTests(unittest.TestCase):
    def test_every_fixture_chunk_renders_identically(self) -> None:
        measured = load_experiment_render()
        chunks = load_chunks()
        self.assertTrue(chunks, "không có chunk nào để so")

        for chunk in chunks:
            for variant in ("V0", "V1", "V2"):
                with self.subTest(chunk=chunk.chunk_id, variant=variant):
                    self.assertEqual(
                        render(variant, chunk.hierarchy_path, chunk.content_text),
                        measured(variant, chunk.hierarchy_path, chunk.content_text),
                    )

    def test_the_motivating_case_from_the_dataset(self) -> None:
        # Lấy nguyên từ docstring của thí nghiệm: "Đối tượng áp dụng" xuất
        # hiện 1.381 lần ở 1.375 văn bản. Nhúng riêng thì không phân biệt nổi.
        path = {
            "điều": {
                "nhãn": "Điều 1",
                "tiêu_đề": "Phạm vi điều chỉnh, đối tượng áp dụng",
                "khoản": {"nhãn": "Khoản 2"},
            }
        }
        self.assertEqual(
            render("V2", path, "Đối tượng áp dụng"),
            "Điều 1. Phạm vi điều chỉnh, đối tượng áp dụng › Khoản 2\n"
            "Đối tượng áp dụng",
        )


if __name__ == "__main__":
    unittest.main()
