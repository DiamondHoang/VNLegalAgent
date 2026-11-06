"""BM25 trên ma trận thưa, trong tiến trình — bản cài đặt của ``LexicalStore``.

**Vì sao trong tiến trình chứ không trong Qdrant.** Qdrant chấm tích vô hướng
giữa hai vector thưa, nên ``k1``, ``b``, ``avgdl`` và ``idf`` phải được
**nướng sẵn vào vector lưu** lúc nạp. Hệ quả: mỗi lần kho thêm văn bản, hai
đại lượng toàn cục ấy lệch dần và phải nạp lại, và không còn quét được tham
số mà không dựng lại chỉ mục. Bản này giữ ``k1``/``b`` là tham số CHẤM ĐIỂM
đúng như lúc đo — ma trận tần suất không đổi.

Đánh đổi phải biết: mỗi tiến trình giữ một bản sao trong RAM
(617.649 × 52.095, 38,8 triệu ô khác 0 — khoảng 0,12% đặc), và chỉ mục không
nằm trong repo. Đây là bước đệm có chủ ý; bản Qdrant là adapter thứ hai đứng
sau cùng một port.

**Tham số là kết quả đo.** ``k1 = 0,9`` (bão hoà sớm: lặp 6 lần chỉ hơn 1 lần
40%) và ``b = 1,0`` (phạt độ dài hết cỡ). ``b`` đã quét: 0,3 / 0,5 / 0,75 cho
tầng A 0,749 / 0,794 / 0,830, đơn điệu, và 1,0 thắng với 0,861 — vì 646/1.000
câu của bộ đề rơi vào điều khoản ngắn, mà ``b`` lớn thì bênh chunk ngắn.
``b = 1,0`` nằm ở BIÊN khoảng cho phép, nên nó có mùi khớp quá mức với bộ đề;
xác nhận lại trước khi đóng băng.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from vnlegalagent.contracts import SemanticCandidate, SemanticCandidates

from .tokenizer import tokenize

#: Tên bộ tệp chỉ mục. ``bm25_title`` = tên văn bản + nội dung. Bản chỉ có
#: nội dung đã đo và cho đúng bằng dense thuần (0,782 so với 0,775), tức là
#: lợi ích đến từ TÊN chứ không từ việc có thêm một kênh từ vựng.
DEFAULT_INDEX_NAME = "bm25_title"

#: Biến môi trường trỏ tới thư mục chứa chỉ mục. Chỉ cần đặt khi chỉ mục
#: nằm ngoài chỗ mặc định.
INDEX_DIR_ENV = "VNLEGAL_BM25_DIR"

#: Chỗ mặc định, tính theo thư mục đang đứng. Phải GIỐNG mặc định ``--out``
#: của ``database/bm25/build_index.py``: hai mặc định lệch nhau thì người
#: dùng dựng chỉ mục xong vẫn phải khai báo đường dẫn, và quên khai báo thì
#: hệ lặng lẽ chạy một kênh.
DEFAULT_INDEX_DIR = os.path.join("data", "bm25")

DEFAULT_K1 = 0.9
DEFAULT_B = 1.0

#: Độ sâu lấy ứng viên của kênh này. Bằng kênh vector, vì RRF 1:1 giả định
#: hai kênh được hỏi ngang nhau. Prefetch 400 và 800 đã thử và không hơn.
DEFAULT_TOP_K = 200

#: Phần đuôi của ``chunk_id`` là ``_<thứ tự 6 chữ số>_<12 ký tự băm>``, nên
#: ``doc_id`` là phần còn lại. Kiểm trên cả 617.649 chunk: khớp 617.649/617.649.
#: KHÔNG dùng ``split("_", 1)``: 218 chunk có ``doc_id`` chứa gạch dưới
#: (``hhtquyetdinh_371``) và cách đó cắt nhầm chúng.
_CHUNK_ID_SUFFIX_PARTS = 2


def doc_id_of(chunk_id: str) -> str:
    """``"<doc_id>_000003_951dc3ac9e72"`` -> ``"<doc_id>"``."""
    return chunk_id.rsplit("_", _CHUNK_ID_SUFFIX_PARTS)[0]


class Bm25LexicalStore:
    """Xếp hạng điều khoản bằng BM25, nạp chỉ mục khi dùng lần đầu.

    Nạp lười vì bộ tệp nặng khoảng 63 MB: một lượt CLI chỉ hỏi làn document
    thì không có lý do gì phải trả giá đó.
    """

    def __init__(
        self,
        index_dir: str | None = None,
        *,
        name: str = DEFAULT_INDEX_NAME,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        self._dir = (
            index_dir
            or os.environ.get(INDEX_DIR_ENV)
            or DEFAULT_INDEX_DIR
        )
        self._name = name
        self._k1 = float(k1)
        self._b = float(b)
        self._loaded = False
        self._lock = asyncio.Lock()
        self._matrix: Any = None
        self._vocab: dict[str, int] = {}
        self._ids: list[str] = []
        self._idf: Any = None
        self._norm: Any = None
        self._rows_by_doc: dict[str, list[int]] = {}

    def _path(self, suffix: str) -> str:
        return os.path.join(self._dir, f"{self._name}.{suffix}")

    def available(self) -> bool:
        """Chỉ mục có mặt không. Thiếu nó thì hệ chạy một kênh, không hỏng."""
        return bool(self._dir) and os.path.exists(self._path("npz"))

    def _load(self) -> None:
        # Nhập ở đây chứ không ở đầu tệp: scipy chỉ cần cho adapter này, và
        # cả gói không nên gãy khi thiếu nó.
        import numpy as np
        from scipy import sparse

        matrix = sparse.load_npz(self._path("npz")).tocsc()
        lengths = np.load(self._path("len.npy"))
        with open(self._path("vocab.json"), encoding="utf-8") as handle:
            vocab = json.load(handle)
        with open(self._path("ids.json"), encoding="utf-8") as handle:
            ids = json.load(handle)

        if matrix.shape[0] != len(ids):
            raise ValueError(
                f"Chỉ mục {self._name}: {matrix.shape[0]} dòng nhưng "
                f"{len(ids)} chunk_id. Lệch một dòng là mọi kết quả trỏ sai "
                "điều khoản mà không có lỗi nào bật ra."
            )

        n = matrix.shape[0]
        df = np.diff(matrix.indptr).astype(np.float32)
        self._idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self._norm = (
            self._k1
            * (1 - self._b + self._b * lengths / max(float(lengths.mean()), 1e-6))
        ).astype(np.float32)

        rows_by_doc: dict[str, list[int]] = {}
        for row, chunk_id in enumerate(ids):
            rows_by_doc.setdefault(doc_id_of(chunk_id), []).append(row)

        self._matrix = matrix
        self._vocab = vocab
        self._ids = ids
        self._rows_by_doc = rows_by_doc
        self._loaded = True

    def _score(self, query: str) -> Any:
        import numpy as np

        scores = np.zeros(len(self._ids), dtype=np.float32)
        matrix = self._matrix
        # ``set`` chứ không phải list: phía câu hỏi bỏ trùng, phía điều khoản
        # giữ tf. Câu hỏi ngắn nên người ta lỡ nhắc hai lần không mang thêm
        # thông tin, và đó cũng là cách lần đo đã chấm.
        for token in set(tokenize(query)):
            column = self._vocab.get(token)
            if column is None:
                continue
            start, end = matrix.indptr[column], matrix.indptr[column + 1]
            rows = matrix.indices[start:end]
            tf = matrix.data[start:end]
            scores[rows] += (
                self._idf[column] * tf * (self._k1 + 1) / (tf + self._norm[rows])
            )
        return scores

    def _top(self, query: str, doc_ids: list[str] | None, top_k: int) -> list[tuple[str, float]]:
        import numpy as np

        scores = self._score(query)
        if doc_ids is not None:
            allowed: list[int] = []
            for doc_id in doc_ids:
                allowed.extend(self._rows_by_doc.get(doc_id, ()))
            if not allowed:
                return []
            subset = np.asarray(allowed, dtype=np.int64)
            values = scores[subset]
        else:
            subset = None
            values = scores

        k = min(int(top_k), len(values))
        if k <= 0:
            return []
        if k >= len(values):
            order = np.argsort(-values, kind="stable")
        else:
            part = np.argpartition(-values, k)[:k]
            order = part[np.argsort(-values[part], kind="stable")]

        # Điểm 0 nghĩa là không có một token nào khớp. Giữ lại thì nó chiếm
        # chỗ trong 200 ứng viên bằng đúng con số không.
        out: list[tuple[str, float]] = []
        for index in order:
            value = float(values[index])
            if value <= 0.0:
                break
            row = int(subset[index]) if subset is not None else int(index)
            out.append((self._ids[row], value))
        return out

    async def search(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> SemanticCandidates:
        """Ứng viên theo khớp chữ. ``qdrant_id`` rỗng — kho này không biết Qdrant."""
        if not query or not query.strip():
            return SemanticCandidates(matches=[])
        # ``doc_ids=[]`` nghĩa là "không văn bản nào hợp lệ", trả về rỗng mà
        # không hỏi gì; ``None`` nghĩa là "không lọc". Giống hệt quy ước của
        # kênh vector — xem infrastructure/qdrant/filters.py.
        if doc_ids is not None and len(doc_ids) == 0:
            return SemanticCandidates(matches=[])

        if not self._loaded:
            async with self._lock:
                if not self._loaded:
                    await asyncio.to_thread(self._load)

        hits = await asyncio.to_thread(self._top, query, doc_ids, top_k)
        return SemanticCandidates(
            matches=[
                SemanticCandidate(
                    rank=position,
                    qdrant_id="",
                    chunk_id=chunk_id,
                    doc_id=doc_id_of(chunk_id),
                    score=score,
                )
                for position, (chunk_id, score) in enumerate(hits, start=1)
            ]
        )


__all__ = [
    "Bm25LexicalStore",
    "DEFAULT_B",
    "DEFAULT_INDEX_DIR",
    "DEFAULT_INDEX_NAME",
    "DEFAULT_K1",
    "DEFAULT_TOP_K",
    "INDEX_DIR_ENV",
    "doc_id_of",
]
