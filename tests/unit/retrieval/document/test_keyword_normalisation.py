"""Keyword normalisation, LIKE escaping and match windows.

The apostrophe case is not hypothetical: 587 of 11.337 ``so_ky_hieu`` values in
the dataset start with one, and the fixture carries a real relationship pair
whose affected document is one of them.
"""

from __future__ import annotations

import unittest

from vnlegalagent.infrastructure.postgres.keyword import (
    escape_like,
    find_match_window,
    keyword_variants,
    normalise_so_ky_hieu,
    title_fallback,
    to_like_patterns,
)

from tests.unit.retrieval.fakes import load_fixture


class NormalisationTests(unittest.TestCase):
    def test_excel_apostrophe_is_stripped(self) -> None:
        self.assertEqual(
            normalise_so_ky_hieu("'112/2025/QĐ-UBND"), "112/2025/QĐ-UBND"
        )

    def test_whitespace_is_trimmed(self) -> None:
        self.assertEqual(normalise_so_ky_hieu("  88/2025/TT-BTC  "), "88/2025/TT-BTC")

    def test_blank_becomes_none_so_no_query_runs(self) -> None:
        for value in (None, "", "   ", "'", "' "):
            with self.subTest(value=value):
                self.assertIsNone(normalise_so_ky_hieu(value))

    def test_fixture_pair_with_apostrophe_normalises(self) -> None:
        pairs = load_fixture("member_a_relationship_pairs.json")
        apostrophe = [p for p in pairs if p["role"] == "apostrophe_so_ky_hieu"]
        self.assertTrue(apostrophe, "fixture must include an apostrophe pair")
        raw = apostrophe[0]["affected_so_ky_hieu"]
        self.assertTrue(raw.startswith("'"))
        self.assertEqual(normalise_so_ky_hieu(raw), raw[1:])


class EscapingTests(unittest.TestCase):
    def test_percent_and_underscore_lose_wildcard_meaning(self) -> None:
        self.assertEqual(escape_like("10%_A"), r"10\%\_A")

    def test_escape_character_is_escaped_first(self) -> None:
        self.assertEqual(escape_like(r"a\b"), r"a\\b")

    def test_patterns_wrap_in_containment_wildcards(self) -> None:
        self.assertEqual(to_like_patterns(["88/2025/TT-BTC"]), ["%88/2025/TT-BTC%"])

    def test_wildcard_in_input_cannot_widen_the_search(self) -> None:
        # Without escaping, '%' here would match every chunk in the document.
        pattern = to_like_patterns(["%"])[0]
        self.assertEqual(pattern, r"%\%%")


class VariantTests(unittest.TestCase):
    def test_document_number_is_the_only_variant_by_default(self) -> None:
        variants = keyword_variants(
            "88/2025/TT-BTC", title="Thông tư số 88/2025/TT-BTC Quy định về abc"
        )
        self.assertEqual(variants, ["88/2025/TT-BTC"])

    def test_title_fallback_is_opt_in_and_strips_the_preamble(self) -> None:
        variants = keyword_variants(
            "88/2025/TT-BTC",
            title="Thông tư số 88/2025/TT-BTC Quy định về quản lý tài chính",
            include_title_fallback=True,
        )
        self.assertEqual(variants[0], "88/2025/TT-BTC")
        self.assertEqual(variants[1], "Quy định về quản lý tài chính")

    def test_short_title_remainder_is_dropped(self) -> None:
        self.assertIsNone(title_fallback("Thông tư số 88/2025/TT-BTC abc"))

    def test_no_usable_keyword_yields_no_variants(self) -> None:
        self.assertEqual(keyword_variants(None), [])
        self.assertEqual(keyword_variants("'"), [])


class MatchWindowTests(unittest.TestCase):
    def test_window_is_centred_on_the_match_not_the_start(self) -> None:
        text = ("mở đầu " * 60) + "bãi bỏ Thông tư 38/2025/TT-BCT kể từ ngày" + (" kết thúc" * 60)
        window = find_match_window(text, ["38/2025/TT-BCT"], radius=40)
        self.assertIsNotNone(window)
        self.assertIn("38/2025/TT-BCT", window)
        self.assertTrue(window.startswith("…"))

    def test_case_insensitive(self) -> None:
        self.assertIsNotNone(find_match_window("Nghị Định ABC", ["nghị định"]))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(find_match_window("không có gì", ["99/9999/XX-YY"]))
        self.assertIsNone(find_match_window("", ["x"]))


if __name__ == "__main__":
    unittest.main()
