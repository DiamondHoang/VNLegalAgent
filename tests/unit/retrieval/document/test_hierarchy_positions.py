"""Chapter/section/article titles reach the model next to the bare labels."""

from __future__ import annotations

import json
import unittest

from vnlegalagent.contracts import DocumentRetrievalAction, DocumentRetrievalRequest
from vnlegalagent.retrieval.document.agent import LegalDocumentRetrievalAgent
from vnlegalagent.retrieval.document.collector import (
    POSITION_TITLE_CHARS,
    EvidenceCollector,
    hierarchy_labels,
    hierarchy_positions,
)

from tests.unit.retrieval.fakes import FakeDocumentStore, ScriptedChatModel, load_chunks, load_documents


def titled_chunk():
    """A real chunk whose article carries a ``tiêu_đề``."""
    for chunk in load_chunks():
        article = chunk.hierarchy_path.get("điều")
        if isinstance(article, dict) and article.get("tiêu_đề"):
            return chunk, article
    raise AssertionError("fixture has no titled article")


class HierarchyPositionTests(unittest.TestCase):
    def test_article_title_is_appended_to_its_label(self) -> None:
        chunk, article = titled_chunk()
        positions = hierarchy_positions(chunk.hierarchy_path)
        self.assertIn(f"{article['nhãn']}. {article['tiêu_đề']}", positions)

    def test_levels_without_a_title_keep_the_bare_label(self) -> None:
        path = {"điều": {"nhãn": "Điều 1", "tiêu_đề": "Phạm vi điều chỉnh",
                         "khoản": {"nhãn": "Khoản 2", "điểm": {"nhãn": "Điểm a"}}}}
        self.assertEqual(
            hierarchy_positions(path),
            ["Điều 1. Phạm vi điều chỉnh", "Khoản 2", "Điểm a"],
        )

    def test_positions_line_up_with_labels(self) -> None:
        for chunk in load_chunks():
            labels = hierarchy_labels(chunk.hierarchy_path)
            positions = hierarchy_positions(chunk.hierarchy_path)
            self.assertEqual(len(labels), len(positions), chunk.chunk_id)
            for label, position in zip(labels, positions):
                self.assertTrue(position.startswith(label), (label, position))

    def test_empty_path_has_no_position(self) -> None:
        self.assertEqual(hierarchy_positions({}), [])

    def test_long_titles_are_capped_for_the_model(self) -> None:
        path = {"chương": {"nhãn": "Chương I", "tiêu_đề": "A " * 400}}
        capped = hierarchy_positions(path, max_title_chars=POSITION_TITLE_CHARS)[0]
        self.assertTrue(capped.endswith("…"))
        self.assertLessEqual(len(capped), len("Chương I. ") + POSITION_TITLE_CHARS + 1)
        self.assertFalse(hierarchy_positions(path)[0].endswith("…"))

    def test_summary_keeps_bare_labels_for_tool_arguments(self) -> None:
        chunk, article = titled_chunk()
        summary = EvidenceCollector().summarise_chunk(chunk)
        self.assertIn(article["nhãn"], summary["labels"])
        self.assertNotIn(f"{article['nhãn']}. {article['tiêu_đề']}", summary["labels"])
        self.assertIn(f"{article['nhãn']}. {article['tiêu_đề']}", summary["position"])


class TitlesReachTheModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_result_seen_by_the_model_contains_the_article_title(self) -> None:
        chunk, article = titled_chunk()
        store = FakeDocumentStore(documents=load_documents(), chunks=load_chunks())
        model = ScriptedChatModel(script=[
            {"tool_calls": [{"name": "get_chunks_by_ids", "args": {"chunk_ids": [chunk.chunk_id]}}]},
            {"content": "xong"},
        ])
        await LegalDocumentRetrievalAgent(model, store).run(
            DocumentRetrievalRequest(
                action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS, chunk_ids=[chunk.chunk_id]
            )
        )
        tool_messages = [m for m in model.calls[1] if getattr(m, "type", "") == "tool"]
        payload = json.loads(tool_messages[0].content)
        self.assertIn(
            f"{article['nhãn']}. {article['tiêu_đề']}",
            payload["chunks"][0]["position"],
        )


if __name__ == "__main__":
    unittest.main()
