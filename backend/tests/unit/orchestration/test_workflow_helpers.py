"""Chuẩn hóa số hiệu văn bản do LLM trích xuất (dev-003: LLM trả cả loại văn bản)."""

import pytest

from vnlegalagent.orchestration.workflow import clean_so_ky_hieu


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Nghị định 189/2025/NĐ-CP", "189/2025/NĐ-CP"),
        ("Nghị định số 189/2025/NĐ-CP,", "189/2025/NĐ-CP"),
        ("189/2025/NĐ-CP", "189/2025/NĐ-CP"),
        ("Thông tư 113/2025/TT-BTC", "113/2025/TT-BTC"),
        ("Luật 59/2020/QH14", "59/2020/QH14"),
        ("Quyết định 54/QĐ-UBND", "54/QĐ-UBND"),
        ("Luật Doanh nghiệp", "Luật Doanh nghiệp"),
        ("  ", None),
        (None, None),
    ],
)
def test_clean_so_ky_hieu(raw: str | None, expected: str | None) -> None:
    assert clean_so_ky_hieu(raw) == expected


def test_narrow_by_issuer_keeps_only_the_place_named_in_the_query() -> None:
    from fakes import make_doc
    from vnlegalagent.orchestration.workflow import _narrow_by_issuer

    docs = [make_doc("a", agency="UBND Thành phố Huế"), make_doc("b", agency="UBND Tỉnh Gia Lai")]
    assert [d.id for d in _narrow_by_issuer("Quyết định 47 của UBND thành phố Huế", docs)] == ["a"]
    assert _narrow_by_issuer("Quyết định 47 về đất đai", docs) == []
