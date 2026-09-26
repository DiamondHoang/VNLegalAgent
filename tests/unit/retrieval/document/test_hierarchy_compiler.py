"""Flat ASCII hierarchy arguments compile to jsonpath predicates.

Pure function tests: no database, no driver. The compiler is the single place
that knows the Vietnamese keys, which is exactly why it is worth pinning down.
"""

from __future__ import annotations

import unittest

from vnlegalagent.infrastructure.postgres.hierarchy import (
    compile_from_contract,
    compile_hierarchy,
)

from tests.unit.retrieval.fakes import load_fixture


class HierarchyCompilerTests(unittest.TestCase):
    def test_no_arguments_means_no_filter(self) -> None:
        predicate = compile_hierarchy()
        self.assertTrue(predicate.is_empty())
        sql, params, next_index = predicate.render(2)
        self.assertEqual((sql, params, next_index), ("", [], 2))

    def test_single_level_produces_one_recursive_predicate(self) -> None:
        sql, params, next_index = compile_hierarchy(dieu="Điều 5").render(2)
        self.assertEqual(sql, "hierarchy_path @? $2::jsonpath")
        self.assertEqual(params, ['$.** ? (@."nhãn" == "Điều 5")'])
        self.assertEqual(next_index, 3)

    def test_multiple_levels_are_anded_with_sequential_placeholders(self) -> None:
        sql, params, next_index = compile_hierarchy(
            chuong="Chương I", dieu="Điều 1", khoan="Khoản 2"
        ).render(2)
        self.assertEqual(
            sql,
            "hierarchy_path @? $2::jsonpath AND "
            "hierarchy_path @? $3::jsonpath AND "
            "hierarchy_path @? $4::jsonpath",
        )
        self.assertEqual(len(params), 3)
        self.assertEqual(next_index, 5)

    def test_recursive_match_covers_both_document_shapes(self) -> None:
        # 369.588 chunks are rooted at chương and 239.265 at điều. A single
        # containment expression would silently drop one of the two groups;
        # `$.**` is what makes one query serve both.
        params = compile_hierarchy(dieu="Điều 1").render(2)[1]
        self.assertTrue(params[0].startswith("$.** ?"))

    def test_no_hierarchy_selects_only_empty_paths(self) -> None:
        predicate = compile_hierarchy(no_hierarchy=True)
        sql, params, next_index = predicate.render(2)
        self.assertEqual(sql, "hierarchy_path = '{}'::jsonb")
        self.assertEqual(params, [])
        self.assertEqual(next_index, 2)
        self.assertTrue(predicate.matches_empty_only)

    def test_no_hierarchy_conflicts_with_a_level_label(self) -> None:
        with self.assertRaises(ValueError):
            compile_hierarchy(dieu="Điều 1", no_hierarchy=True)

    def test_quotes_in_a_label_cannot_break_the_jsonpath(self) -> None:
        params = compile_hierarchy(dieu='Điều "1"').render(2)[1]
        self.assertIn('\\"', params[0])
        self.assertTrue(params[0].endswith('")'))

    def test_contract_dict_collects_labels_at_every_depth(self) -> None:
        nested = {
            "chương": {
                "nhãn": "Chương I",
                "tiêu_đề": "NHỮNG QUY ĐỊNH CHUNG",
                "điều": {"nhãn": "Điều 1", "khoản": {"nhãn": "Khoản 2"}},
            }
        }
        params = compile_from_contract(nested).render(2)[1]
        self.assertEqual(
            params,
            [
                '$.** ? (@."nhãn" == "Chương I")',
                '$.** ? (@."nhãn" == "Điều 1")',
                '$.** ? (@."nhãn" == "Khoản 2")',
            ],
        )

    def test_contract_titles_are_not_treated_as_labels(self) -> None:
        params = compile_from_contract(
            {"chương": {"nhãn": "Chương I", "tiêu_đề": "KHÔNG PHẢI NHÃN"}}
        ).render(2)[1]
        self.assertEqual(len(params), 1)

    def test_empty_contract_dict_means_no_filter(self) -> None:
        self.assertTrue(compile_from_contract({}).is_empty())
        self.assertTrue(compile_from_contract(None).is_empty())

    def test_every_fixture_hierarchy_compiles(self) -> None:
        # Real shapes from the dataset, including the empty ones.
        for row in load_fixture("member_a_chunks.json"):
            with self.subTest(chunk=row["chunk_id"]):
                compile_from_contract(row["hierarchy_path"]).render(2)


if __name__ == "__main__":
    unittest.main()
