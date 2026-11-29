from vnlegalagent.infrastructure.qdrant import bm25_doc_vector, sparse_vector


def _weight(vec, token_text: str) -> float:
    (idx,) = sparse_vector(token_text).indices
    return dict(zip(vec.indices, vec.values, strict=True))[idx]


def test_bm25_penalizes_long_chunks_and_saturates_tf() -> None:
    short = bm25_doc_vector("thử việc " + "x " * 10)
    long = bm25_doc_vector("thử việc " + "y " * 500)
    assert _weight(short, "thử") > _weight(long, "thử")  # cùng tf, đoạn dài bị chuẩn hóa xuống
    many = bm25_doc_vector("lương " * 50)
    assert _weight(many, "lương") < 2.2 + 1e-9  # bão hòa theo k1 (< k1+1)


def test_query_vector_uses_unit_weights() -> None:
    q = sparse_vector("lương lương thử việc")
    assert q.values == [1.0, 1.0, 1.0]  # 3 token duy nhất
