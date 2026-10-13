"""The title escalation ladder, and the identifiers it must never touch.

Two things are being protected here, and they pull in opposite directions:

* a title search should keep working when the person drops diacritics or
  mistypes a word;
* a ``so_ky_hieu``, ``id`` or ``chunk_id`` lookup must stay exact, because a
  confidently wrong document is worse than no document.

Every document used below comes from tests/fixtures/member_a_documents.json,
extracted from the 2026-09-24 export.
"""

from __future__ import annotations

import json
import unittest

from vnlegalagent.infrastructure.postgres.errors import TitleSearchUnavailable
from vnlegalagent.infrastructure.postgres.title_search import (
    DEFAULT_MIN_SIMILARITY,
    MIN_ALLOWED_SIMILARITY,
    TitleStrategy,
    clamp_similarity,
    fold,
    is_fuzzy_worthwhile,
)
from vnlegalagent.retrieval.document.collector import EvidenceCollector
from vnlegalagent.retrieval.document.title_ladder import search_title
from vnlegalagent.retrieval.document.tools import document_retrieval_tools

from tests.unit.retrieval.fakes import FakeDocumentStore, load_chunks, load_documents


def strip_diacritics_from(title: str) -> str:
    return fold(title)


class FoldTests(unittest.TestCase):
    def test_folding_matches_the_sql_definition_shape(self) -> None:
        self.assertEqual(fold("Thông tư số 88/2025/TT-BTC"), "thong tu so 88/2025/tt-btc")
        self.assertEqual(fold("NGHỊ ĐỊNH"), "nghi dinh")
        self.assertEqual(fold("Quyết định"), "quyet dinh")

    def test_d_with_stroke_is_folded_like_unaccent_does(self) -> None:
        # đ carries no combining mark, so NFD alone leaves it; PostgreSQL's
        # unaccent dictionary maps it to d and the Python mirror must agree.
        self.assertEqual(fold("Đoàn Đào"), "doan dao")
        self.assertNotIn("đ", fold("Điều"))

    def test_the_characters_unaccent_rewrites_but_nfd_does_not(self) -> None:
        # Đo bằng experiments/title_fold/probe.py trên từ điển thật:
        # trước bảng này, 131/11.337 tiêu đề fold khác nhau giữa hai bên.
        self.assertEqual(
            fold("Bộ Lao động – Thương binh"),
            "bo lao dong - thuong binh",
        )
        self.assertEqual(fold("“quy định”"), '"quy dinh"')
        self.assertEqual(fold("người lao động’s"), "nguoi lao dong's")

    def test_eth_is_folded_like_d_because_the_corpus_confuses_them(self) -> None:
        # Ð (ETH) không phải Đ (D WITH STROKE) nhưng trông hệt nhau, và kho
        # dữ liệu có cả hai. unaccent đưa cả hai về d; bên này phải theo.
        self.assertEqual(fold("Ðảng"), fold("Đảng"))
        self.assertEqual(fold("Ðảng"), "dang")

    def test_a_character_unaccent_leaves_alone_is_left_alone(self) -> None:
        # NO-BREAK SPACE là cái bẫy: trông rất đáng ánh xạ, nhưng unaccent
        # không động tới. Thêm nó vào bảng là tự tạo ra đúng cái lệch mà
        # bảng sinh ra để khắc phục.
        self.assertEqual(fold("số\u00a090"), "so\u00a090")

    def test_folding_is_idempotent(self) -> None:
        once = fold("Ủy ban nhân dân tỉnh Hưng Yên")
        self.assertEqual(fold(once), once)

    def test_empty_and_none(self) -> None:
        self.assertEqual(fold(None), "")
        self.assertEqual(fold(""), "")


class ThresholdTests(unittest.TestCase):
    def test_default_is_used_when_unset(self) -> None:
        self.assertEqual(clamp_similarity(None), DEFAULT_MIN_SIMILARITY)

    def test_a_caller_cannot_widen_below_the_floor(self) -> None:
        # The caller may be an LLM; 0.0 would mean "every document, ranked".
        self.assertEqual(clamp_similarity(0.0), MIN_ALLOWED_SIMILARITY)
        self.assertEqual(clamp_similarity(-5), MIN_ALLOWED_SIMILARITY)

    def test_above_one_is_clamped(self) -> None:
        self.assertEqual(clamp_similarity(4.2), 1.0)

    def test_short_fragments_are_not_worth_fuzzy_matching(self) -> None:
        self.assertFalse(is_fuzzy_worthwhile("học"))
        self.assertFalse(is_fuzzy_worthwhile(""))
        self.assertTrue(is_fuzzy_worthwhile("mức học phí"))


class LadderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=load_chunks())
        self.titled = next(d for d in self.documents if d.title and len(d.title) > 40)

    async def test_a_page_that_hit_the_cap_is_not_an_answer(self) -> None:
        # Đo được trên cơ sở dữ liệu thật: nấc SIMILARITY gần như luôn trả
        # đủ trần, và trong đó bản vàng có khi nằm ở hạng 42. Khác rỗng
        # không có nghĩa là đã định danh được.
        result = await search_title(self.store, "số", limit=2)

        self.assertEqual(len(result.documents), 2)
        self.assertTrue(result.saturated)
        self.assertEqual(result.limit, 2)
        self.assertIn("chạm trần", result.as_note())

    async def test_a_result_below_the_cap_is_an_answer(self) -> None:
        # Mặt còn lại: cờ bão hoà không được bật bừa, nếu không thì mọi kết
        # quả đều bị gắn nhãn đáng ngờ và cái nhãn ấy thành vô nghĩa.
        fragment = self.titled.title[10:40]
        result = await search_title(self.store, fragment)

        self.assertFalse(result.saturated)
        self.assertNotIn("chạm trần", result.as_note())

    async def test_exact_substring_stops_at_the_first_rung(self) -> None:
        fragment = self.titled.title[10:40]
        result = await search_title(self.store, fragment)
        self.assertEqual(result.strategy, TitleStrategy.EXACT)
        self.assertIn(self.titled.id, [d.id for d in result.documents])
        # The widened statements must not even be reached.
        self.assertNotIn("find_documents_by_folded_title", self.store.call_names)

    async def test_missing_diacritics_fall_through_to_the_folded_rung(self) -> None:
        fragment = self.titled.title[10:40]
        without = strip_diacritics_from(fragment)
        if without == fragment.lower():
            self.skipTest("fixture title fragment carries no diacritics")

        result = await search_title(self.store, without)
        self.assertEqual(result.strategy, TitleStrategy.FOLDED)
        self.assertIn(self.titled.id, [d.id for d in result.documents])
        self.assertEqual(result.attempted, (TitleStrategy.EXACT,))
        self.assertIn("bỏ dấu", result.as_note())

    async def test_a_typo_reaches_the_similarity_rung(self) -> None:
        fragment = self.titled.title[10:40]
        typo = fold(fragment)[:-3] + "xqz"
        result = await search_title(self.store, typo, min_similarity=0.4)
        self.assertIn(
            result.strategy, {TitleStrategy.SIMILARITY, TitleStrategy.NONE}
        )
        if result.strategy is TitleStrategy.SIMILARITY:
            self.assertIn("GẦN ĐÚNG", result.as_note())
            self.assertEqual(
                result.attempted, (TitleStrategy.EXACT, TitleStrategy.FOLDED)
            )

    async def test_nothing_found_reports_every_rung_attempted(self) -> None:
        result = await search_title(self.store, "zzzz khong ton tai zzzz")
        self.assertEqual(result.strategy, TitleStrategy.NONE)
        self.assertEqual(
            result.attempted,
            (TitleStrategy.EXACT, TitleStrategy.FOLDED, TitleStrategy.SIMILARITY),
        )
        self.assertFalse(result.migration_required)

    async def test_a_short_fragment_never_reaches_similarity(self) -> None:
        await search_title(self.store, "abc")
        self.assertNotIn("find_documents_by_title_similarity", self.store.call_names)

    async def test_a_store_with_only_the_port_methods_says_so(self) -> None:
        """Kho chỉ có 5 method của port: tụt nấc thì phải KÊU, không im.

        Port khai báo 5 method, adapter Postgres có 7 — hai cái thừa là nấc
        FOLDED và SIMILARITY. Ai viết một store mới theo port sẽ cài đủ 5,
        isinstance vẫn True, rồi tìm theo tiêu đề lặng lẽ chỉ còn khớp
        chính xác. Người đó đọc "không tìm thấy" rồi kết luận dữ liệu không
        có, trong khi hai nấc chưa từng chạy.

        Bản đối xứng của test thiếu-migration ngay dưới: cùng hậu quả, và
        giờ cùng được báo ra.
        """

        class PortOnlyStore:
            """Đúng 5 method của ports/document_store.py, không hơn."""

            async def find_documents(self, **kwargs):
                return []

        result = await search_title(PortOnlyStore(), "mot tieu de khong co that")

        self.assertEqual(result.strategy, TitleStrategy.NONE)
        self.assertEqual(
            result.unsupported_rungs,
            (TitleStrategy.FOLDED, TitleStrategy.SIMILARITY),
        )
        self.assertIn("thiếu nấc", result.as_note())
        self.assertIn("FOLDED", result.as_note())

    async def test_a_caller_turning_a_rung_off_is_not_a_missing_method(self) -> None:
        # allow_folded=False là lựa chọn, không phải khuyết tật. Lẫn hai thứ
        # này thì mọi lượt gọi có chủ đích đều bị gắn nhãn "kho thiếu".
        result = await search_title(
            self.store, "mot tieu de khong co that",
            allow_folded=False, allow_similarity=False,
        )
        self.assertEqual(result.unsupported_rungs, ())

    async def test_missing_migration_degrades_instead_of_failing(self) -> None:
        self.store.title_search_migrated = False
        result = await search_title(self.store, "mot tieu de khong co that")
        self.assertEqual(result.strategy, TitleStrategy.NONE)
        self.assertTrue(result.migration_required)
        self.assertIn("001_title_search.sql", result.as_note())
        # Having failed on the folded rung, it must not then try similarity
        # and raise the same error a second time.
        self.assertNotIn("find_documents_by_title_similarity", self.store.call_names)

    async def test_the_store_raises_a_clean_error_for_a_missing_migration(self) -> None:
        self.store.title_search_migrated = False
        with self.assertRaises(TitleSearchUnavailable) as caught:
            await self.store.find_documents_by_folded_title("bất kỳ")
        message = str(caught.exception)
        self.assertIn("001_title_search.sql", message)
        # The message reaches an LLM; it must not carry a DSN or raw SQL.
        for leak in ("postgres://", "password", "SELECT ", "abc@123"):
            self.assertNotIn(leak, message)


class IdentifiersStayExactTests(unittest.IsolatedAsyncioTestCase):
    """The guarantee the document lane is built on, asserted directly."""

    def setUp(self) -> None:
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=load_chunks())
        self.collector = EvidenceCollector()
        self.tools = {
            t.name: t for t in document_retrieval_tools(self.store, self.collector)
        }

    async def test_one_wrong_character_in_so_ky_hieu_still_finds_nothing(self) -> None:
        target = next(d for d in self.documents if d.so_ky_hieu)
        broken = target.so_ky_hieu[:-1] + "Z"
        payload = json.loads(await self.tools["find_documents"].ainvoke({"so_ky_hieu": broken}))
        self.assertEqual(payload["count"], 0)

    async def test_a_wrong_so_ky_hieu_does_not_escalate_to_fuzzy(self) -> None:
        # The escalation is for titles only. Widening an identifier would
        # return a plausible, wrong document - the one failure this lane
        # exists to prevent.
        target = next(d for d in self.documents if d.so_ky_hieu)
        broken = target.so_ky_hieu[:-1] + "Z"
        await self.tools["find_documents"].ainvoke({"so_ky_hieu": broken})
        self.assertNotIn("find_documents_by_folded_title", self.store.call_names)
        self.assertNotIn("find_documents_by_title_similarity", self.store.call_names)

    async def test_title_plus_so_ky_hieu_does_not_escalate(self) -> None:
        # Escalating here would drop the so_ky_hieu constraint and answer a
        # looser question than the one that was asked.
        await self.tools["find_documents"].ainvoke(
            {"so_ky_hieu": "khong-ton-tai", "title": "mức học phí phổ thông"}
        )
        self.assertNotIn("find_documents_by_folded_title", self.store.call_names)

    async def test_title_plus_metadata_filter_does_not_escalate(self) -> None:
        await self.tools["find_documents"].ainvoke(
            {
                "title": "mot tieu de khong co that",
                "metadata_filters": {"loai_van_ban": "Thông tư"},
            }
        )
        self.assertNotIn("find_documents_by_folded_title", self.store.call_names)

    async def test_a_pure_title_search_does_escalate_and_says_so(self) -> None:
        titled = next(d for d in self.documents if d.title and len(d.title) > 40)
        without = fold(titled.title[10:40])
        payload = json.loads(
            await self.tools["find_documents"].ainvoke({"title": without})
        )
        self.assertIn("title_strategy", payload)
        if payload["count"]:
            self.assertIn(
                payload["title_strategy"],
                {TitleStrategy.FOLDED, TitleStrategy.SIMILARITY, TitleStrategy.EXACT},
            )
            self.assertIn("title_note", payload)

    async def test_an_exact_title_hit_is_labelled_exact(self) -> None:
        titled = next(d for d in self.documents if d.title and len(d.title) > 40)
        payload = json.loads(
            await self.tools["find_documents"].ainvoke({"title": titled.title[10:40]})
        )
        self.assertEqual(payload["title_strategy"], TitleStrategy.EXACT)
        self.assertGreater(payload["count"], 0)


class LadderRungReachesTheTraceTests(unittest.IsolatedAsyncioTestCase):
    """Nấc nào trả lời phải đi ra tới dấu vết, không dừng ở model.

    Lần chạy thật trên 11.337 văn bản: câu 'xử phạt vi phạm giao thông đường
    bộ' khớp chuỗi con 0 văn bản nhưng trả về 42. Tức là thang đã leo lên nấc
    tương tự và mọi kết quả đều GẦN ĐÚNG — mà dấu vết lúc đó chỉ in "42 dòng",
    đọc y hệt một lần khớp chính xác. Một kết quả gần đúng trông như chính xác
    thì tệ hơn không có kết quả.
    """

    def setUp(self) -> None:
        self.documents = load_documents()
        self.store = FakeDocumentStore(documents=self.documents, chunks=[])

    async def call(self, title: str):
        collector = EvidenceCollector()
        tools = {t.name: t for t in document_retrieval_tools(self.store, collector)}
        await tools["find_documents"].ainvoke({"title": title})
        return collector.trace[0]

    async def test_exact_hit_is_labelled_exact(self) -> None:
        fragment = next(d.title for d in self.documents if d.title)[:25]
        step = await self.call(fragment)
        self.assertEqual(step.notes.get("title_strategy"), "EXACT")
        self.assertIn("nấc EXACT", step.describe())
        self.assertNotIn("GẦN ĐÚNG", step.describe())

    async def test_widened_hit_is_labelled_approximate(self) -> None:
        step = await self.call("khong mot tieu de nao chua nguyen van cum nay")
        strategy = step.notes.get("title_strategy")
        if strategy and strategy != "EXACT":
            self.assertIn("GẦN ĐÚNG", step.describe())

    async def test_missing_migration_is_called_out(self) -> None:
        """Thiếu migration thì thang tụt về nấc 1 — phải nói ra.

        Tụt êm sẽ đọc thành "fuzzy không ăn thua", trong khi nó chưa từng chạy.
        """
        self.store.title_search_migrated = False
        step = await self.call("khong mot tieu de nao chua nguyen van cum nay")
        self.assertTrue(step.notes.get("title_search_degraded"))
        self.assertIn("chưa chạy migration", step.describe())


if __name__ == "__main__":
    unittest.main()
