"""Rank bookkeeping for the reranked arms, checked without a GPU.

The cross-encoder itself is not under test here — a fake scorer stands in for
it. What is under test is the arithmetic around it, because that is where a
mistake would quietly flatter the method: crediting the reranker with recall
it never had, or letting a block of tied scores reorder a run.
"""

from __future__ import annotations

import unittest

from rerank import ARMS, rerank_one
from variants import render


def call(order, gold_row, top_k, scorer, *, texts=None, question="q"):
    seen: list[list[str]] = []

    def score_pairs(pairs):
        seen.extend(pairs)
        return scorer(pairs)

    rank = rerank_one(
        retrieval_order=order,
        gold_row=gold_row,
        top_k=top_k,
        score_pairs=score_pairs,
        build_text=(texts or (lambda cid: f"text {cid}")),
        question=question,
        chunk_id_of=lambda row: f"c{row}",
    )
    return rank, seen


class RankBookkeepingTests(unittest.TestCase):
    def test_gold_outside_the_shortlist_keeps_its_retrieval_rank(self) -> None:
        # The reranker never sees it. Recording anything better would credit
        # it with recall the retriever did not deliver.
        order = list(range(100))
        rank, seen = call(order, gold_row=70, top_k=50, scorer=lambda p: [0.0] * len(p))
        self.assertEqual(rank, 71)
        self.assertEqual(seen, [], "it scored pairs for a gold chunk outside top-k")

    def test_a_perfect_reranker_puts_gold_first(self) -> None:
        order = [5, 9, 3, 7, 1]
        rank, _ = call(
            order,
            gold_row=7,
            top_k=5,
            scorer=lambda pairs: [9.0 if "c7" in p[1] else 0.0 for p in pairs],
        )
        self.assertEqual(rank, 1)

    def test_a_useless_reranker_cannot_invent_recall(self) -> None:
        # All scores equal: the retriever's order must survive untouched.
        order = [5, 9, 3, 7, 1]
        rank, _ = call(order, gold_row=7, top_k=5, scorer=lambda p: [1.0] * len(p))
        self.assertEqual(rank, 4, "ties did not fall back to retrieval order")

    def test_ties_are_broken_deterministically(self) -> None:
        order = [5, 9, 3, 7, 1]
        results = {
            call(order, gold_row=g, top_k=5, scorer=lambda p: [0.5] * len(p))[0]
            for g in (5,)
        }
        self.assertEqual(results, {1})
        for _ in range(5):
            rank, _ = call(order, gold_row=3, top_k=5, scorer=lambda p: [0.5] * len(p))
            self.assertEqual(rank, 3)

    def test_a_harmful_reranker_is_recorded_as_harmful(self) -> None:
        # Gold retrieved at 1, pushed to last by the scorer. The experiment
        # has to be able to show the reranker making things worse.
        order = [7, 5, 9, 3, 1]
        rank, _ = call(
            order,
            gold_row=7,
            top_k=5,
            scorer=lambda pairs: [-1.0 if "c7" in p[1] else 1.0 for p in pairs],
        )
        self.assertEqual(rank, 5)

    def test_rank_never_exceeds_the_shortlist_when_gold_is_inside_it(self) -> None:
        order = list(range(100))
        for gold in (0, 7, 49):
            rank, _ = call(order, gold_row=gold, top_k=50, scorer=lambda p: [0.0] * len(p))
            self.assertLessEqual(rank, 50)
            self.assertEqual(rank, gold + 1)

    def test_only_the_shortlist_is_scored(self) -> None:
        order = list(range(100))
        _, seen = call(order, gold_row=2, top_k=10, scorer=lambda p: [0.0] * len(p))
        self.assertEqual(len(seen), 10)
        self.assertTrue(all(p[0] == "q" for p in seen))


class ArmTextTests(unittest.TestCase):
    """Each arm must feed the reranker the text its name promises."""

    HIERARCHY = {"điều": {"nhãn": "Điều 7", "tiêu_đề": "Thẩm định", "khoản": {"nhãn": "Khoản 5"}}}
    CONTENT = "Thời gian thẩm định không quá 30 ngày."

    def test_plain_arms_feed_bare_provision_text(self) -> None:
        for arm in ("R0_plain", "R2_plain"):
            _, text_variant = ARMS[arm]
            self.assertEqual(
                render(text_variant, self.HIERARCHY, self.CONTENT), self.CONTENT
            )

    def test_prefixed_arms_feed_the_heading_too(self) -> None:
        for arm in ("R0_prefixed", "R2_prefixed"):
            _, text_variant = ARMS[arm]
            rendered = render(text_variant, self.HIERARCHY, self.CONTENT)
            self.assertIn("Thẩm định", rendered)
            self.assertTrue(rendered.endswith(self.CONTENT))

    def test_arms_cover_both_indexes_and_both_texts(self) -> None:
        # The 2x2 is the point: without it, "the reranker helped" could not be
        # told apart from "the prefix helped".
        self.assertEqual(
            {(idx, txt) for idx, txt in ARMS.values()},
            {("V0", "V0"), ("V0", "V2"), ("V2", "V0"), ("V2", "V2")},
        )

    def test_the_free_win_arm_retrieves_from_the_unchanged_index(self) -> None:
        # R0_prefixed is the one that would need no corpus re-embedding.
        index_name, text_variant = ARMS["R0_prefixed"]
        self.assertEqual(index_name, "V0")
        self.assertEqual(text_variant, "V2")


if __name__ == "__main__":
    unittest.main()
