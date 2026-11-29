"""Biên dịch nhãn phân cấp thành jsonpath và chuẩn hoá từ khoá (port từ nhánh gốc)."""

from __future__ import annotations

import pytest

from vnlegalagent.ports.hierarchy import compile_from_contract, compile_hierarchy
from vnlegalagent.ports.keyword import (
    escape_like,
    find_match_window,
    keyword_variants,
    to_like_patterns,
)


def test_empty_hierarchy_is_no_filter() -> None:
    assert compile_hierarchy().is_empty()


def test_labels_become_jsonpath_params_in_order() -> None:
    pred = compile_hierarchy(dieu="Điều 5", khoan="Khoản 2")
    sql, params, nxt = pred.render(3)
    assert sql == "hierarchy_path @? $3::jsonpath AND hierarchy_path @? $4::jsonpath"
    assert params[0] == '$.** ? (@."nhãn" == "Điều 5")'
    assert nxt == 5


def test_no_hierarchy_excludes_labels() -> None:
    assert compile_hierarchy(no_hierarchy=True).matches_empty_only
    with pytest.raises(ValueError):
        compile_hierarchy(dieu="Điều 1", no_hierarchy=True)


def test_contract_dict_collects_labels_at_any_depth() -> None:
    pred = compile_from_contract({"chương": {"nhãn": "Chương I", "điều": {"nhãn": "Điều 3"}}})
    assert len(pred.params) == 2


def test_keyword_strips_excel_apostrophe() -> None:
    assert keyword_variants("'112/2025/QĐ-UBND") == ["112/2025/QĐ-UBND"]
    assert keyword_variants("   ") == []


def test_like_patterns_escape_wildcards() -> None:
    assert escape_like("50%_x") == r"50\%\_x"
    assert to_like_patterns(["a%"]) == [r"%a\%%"]


def test_match_window_centres_on_hit() -> None:
    text = "x" * 300 + " 28/2025/QĐ-TTg " + "y" * 300
    window = find_match_window(text, ["28/2025/QĐ-TTg"], radius=10)
    assert (
        window is not None
        and "28/2025/QĐ-TTg" in window
        and window.startswith("…")
        and window.endswith("…")
    )
