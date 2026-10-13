"""Variant rendering, checked against chunks taken from the real dataset.

Run from the repository root::

    python -m unittest discover -s experiments/hierarchy_prefix -t .
"""

from __future__ import annotations

import json
import os
import unittest

from variants import (
    VARIANTS,
    has_heading_text,
    has_hierarchy,
    render,
    walk_levels,
)

FIXTURE = os.path.join(
    os.path.dirname(__file__), "..", "..", "tests", "fixtures", "member_a_chunks.json"
)

# The exact chunk that motivated the experiment, copied from
# tests/fixtures/member_a_chunks.json. Kept inline so the reasoning is
# readable next to the assertions.
MOTIVATING = {
    "hierarchy_path": {
        "điều": {
            "nhãn": "Điều 1",
            "tiêu_đề": "Phạm vi điều chỉnh, đối tượng áp dụng",
            "khoản": {"nhãn": "Khoản 2"},
        }
    },
    "content_text": "Đối tượng áp dụng",
}


class RenderTests(unittest.TestCase):
    def test_v0_is_the_bare_provision(self) -> None:
        self.assertEqual(
            render("V0", MOTIVATING["hierarchy_path"], MOTIVATING["content_text"]),
            "Đối tượng áp dụng",
        )

    def test_v1_adds_labels_only(self) -> None:
        self.assertEqual(
            render("V1", MOTIVATING["hierarchy_path"], MOTIVATING["content_text"]),
            "Điều 1 › Khoản 2\nĐối tượng áp dụng",
        )

    def test_v2_adds_the_heading_text(self) -> None:
        self.assertEqual(
            render("V2", MOTIVATING["hierarchy_path"], MOTIVATING["content_text"]),
            "Điều 1. Phạm vi điều chỉnh, đối tượng áp dụng › Khoản 2\n"
            "Đối tượng áp dụng",
        )

    def test_v2_differs_from_v1_only_when_a_heading_exists(self) -> None:
        # Khoản 2 carries no tiêu_đề of its own; the difference comes from Điều 1.
        without_heading = {"điều": {"nhãn": "Điều 5", "khoản": {"nhãn": "Khoản 1"}}}
        self.assertEqual(
            render("V1", without_heading, "x"), render("V2", without_heading, "x")
        )
        self.assertFalse(has_heading_text(without_heading))

    def test_empty_hierarchy_renders_identically_under_every_variant(self) -> None:
        # 62.982 chunks are in this state; they must not look like an improvement.
        rendered = {render(v, {}, "Căn cứ Luật Tổ chức chính quyền địa phương") for v in VARIANTS}
        self.assertEqual(len(rendered), 1)
        self.assertFalse(has_hierarchy({}))

    def test_article_rooted_chunks_work_without_a_chapter(self) -> None:
        # 239.265 chunks have no chương above them.
        path = {"điều": {"nhãn": "Điều 12", "tiêu_đề": "Mức phạt"}}
        self.assertEqual(render("V2", path, "Phạt tiền."), "Điều 12. Mức phạt\nPhạt tiền.")

    def test_chapter_rooted_chunks_keep_outer_to_inner_order(self) -> None:
        path = {
            "chương": {
                "nhãn": "Chương II",
                "tiêu_đề": "Xử phạt",
                "điều": {"nhãn": "Điều 12", "khoản": {"nhãn": "Khoản 3"}},
            }
        }
        self.assertEqual(
            render("V1", path, "Phạt tiền."), "Chương II › Điều 12 › Khoản 3\nPhạt tiền."
        )

    def test_unknown_variant_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render("V9", {}, "x")

    def test_content_is_never_lost(self) -> None:
        # Whatever the prefix, the provision text must survive verbatim as the
        # tail — the experiment compares retrieval, not summarisation.
        path = MOTIVATING["hierarchy_path"]
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                self.assertTrue(render(variant, path, "Phạt tiền.").endswith("Phạt tiền."))


class RealFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(os.path.normpath(FIXTURE), encoding="utf-8") as handle:
            cls.rows = json.load(handle)

    def test_every_fixture_chunk_renders_under_every_variant(self) -> None:
        for row in self.rows:
            for variant in VARIANTS:
                with self.subTest(chunk_id=row["chunk_id"], variant=variant):
                    out = render(variant, row.get("hierarchy_path"), row["content_text"])
                    self.assertIsInstance(out, str)
                    self.assertTrue(out.endswith(row["content_text"]))

    def test_the_fixture_contains_both_strata(self) -> None:
        with_h = [r for r in self.rows if has_hierarchy(r.get("hierarchy_path"))]
        without_h = [r for r in self.rows if not has_hierarchy(r.get("hierarchy_path"))]
        self.assertTrue(with_h, "no positioned chunks in the fixture")
        self.assertTrue(without_h, "no preamble chunks in the fixture")

    def test_prefix_actually_changes_most_positioned_chunks(self) -> None:
        positioned = [r for r in self.rows if has_hierarchy(r.get("hierarchy_path"))]
        changed = [
            r
            for r in positioned
            if render("V2", r.get("hierarchy_path"), r["content_text"]) != r["content_text"]
        ]
        self.assertEqual(len(changed), len(positioned))

    def test_walk_levels_never_loops_on_real_data(self) -> None:
        for row in self.rows:
            levels = walk_levels(row.get("hierarchy_path"))
            self.assertLessEqual(len(levels), len(("chương", "mục", "tiểu_mục", "điều", "khoản", "điểm")))


if __name__ == "__main__":
    unittest.main()
