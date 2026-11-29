import importlib
from pathlib import Path


def test_ocr_punctuation_spacing_is_not_a_text_error(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts" / "agents"))
    evaluation = importlib.import_module("test_legal_evidence_analysis")
    assert evaluation._text_ok(
        "Điều kiện:\n- Thửa đất hợp lệ;\n- Có hồ sơ.", "Điều kiện:-Thửa đất hợp lệ;-Có hồ sơ."
    )
    assert evaluation._text_ok("Xây dựng- Chuyển giao", "Xây dựng-Chuyển giao")
    assert not evaluation._text_ok("Mức hỗ trợ 30%", "Mức hỗ trợ 20%")
    assert not evaluation._text_ok("Không được chuyển giao", "Được chuyển giao")
