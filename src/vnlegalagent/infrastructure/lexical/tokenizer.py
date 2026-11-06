"""Tách từ cho kênh BM25 — ĐỊNH NGHĨA DUY NHẤT.

Chỉ mục và câu truy vấn phải đi qua đúng hàm này. Dựng lại logic ở chỗ khác
là tạo hai bản sẽ trôi ra xa nhau lặng lẽ: một bước chuẩn hoá NFC khác nhau
giữa lúc dựng và lúc tra làm chỉ mục thành vô dụng mà không có lỗi nào bật ra.

**Tách theo ÂM TIẾT, không tách từ.** Đã đo ba cách trên cùng cấu hình::

    âm tiết (đang dùng)   rec@200 0,904   tầng A 0,861
    âm tiết + bigram              0,893          0,841
    underthesea                   0,881          0,830

underthesea thua có ý nghĩa thống kê (McNemar +12/−35, p = 0,001, qua Holm).
Cơ chế: BM25 ở đây sống nhờ khớp chữ của TÊN VĂN BẢN, mà tách âm tiết hỏng
dần đều — câu hỏi viết "vật tư" vẫn ăn được "vật" của tiêu đề. Tách từ thì
được ăn cả ngã về không: "vật_tư" không khớp "vật_liệu". Số câu mà riêng kênh
từ vựng tìm ra tụt từ 149 xuống 131 khi đổi sang underthesea.

Không bỏ dấu, không có danh sách hư từ. Dấu thanh phân biệt nghĩa trong tiếng
Việt, và idf tự dìm hư từ: "định" có mặt ở 582.647/617.649 chunk nên idf của
nó chỉ 0,06.
"""

from __future__ import annotations

import re
import unicodedata

#: Cắt ở mọi thứ không phải chữ hoặc số. ``re.UNICODE`` để ``\w`` ôm cả chữ
#: có dấu — thiếu cờ này thì "điều" bị cắt thành "i" và "u".
TOKEN_SPLIT = re.compile(r"[^\w]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """NFC, thường hoá, rồi cắt. Giữ nguyên thứ tự và số lần lặp."""
    normalised = unicodedata.normalize("NFC", text or "").lower()
    return [token for token in TOKEN_SPLIT.split(normalised) if token]


__all__ = ["TOKEN_SPLIT", "tokenize"]
