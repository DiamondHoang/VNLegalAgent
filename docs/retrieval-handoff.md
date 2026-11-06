# Làn semantic — cách dùng và cách bàn giao

Dành cho người gọi làn này: khâu tổng hợp câu trả lời, điều phối, hoặc bất
kỳ ai cần lấy điều khoản liên quan tới một câu hỏi. Cấu hình và số đo nằm ở
[`retrieval-config.md`](retrieval-config.md); file này chỉ nói **gọi thế nào
và giao nhận cái gì**.

## Làn này trả ra cái gì

`SemanticCandidates` — một danh sách **con trỏ có thứ hạng**, không phải bằng
chứng:

```python
SemanticCandidate(rank=1, chunk_id="...", doc_id="...", qdrant_id="...", score=5.43)
```

Ba điều bất di bất dịch:

**Nguyên văn không bao giờ ra từ Qdrant.** Payload của Qdrant cố ý chỉ chứa
`chunk_id` và `doc_id`. Muốn có chữ thì hỏi PostgreSQL theo `chunk_id`. Đây
là bất biến được bảo đảm bằng chính cách lưu trữ, không phải bằng quy ước.

**`qdrant_id` có thể rỗng.** Ứng viên do riêng kênh BM25 tìm ra thì kho từ
vựng không biết gì về Qdrant. Đó không phải trường hợp hiếm — 149 câu trong
bộ đề 1.000 câu chỉ có kênh từ vựng tìm ra.

**`score` đổi thang đo ba lần dọc đường ống.** Cosine của Qdrant → điểm RRF
(quanh `1/20`) → logit của cross-encoder (không chặn, **có thể âm**). Chỉ
dùng nó để sắp xếp. Đừng so với ngưỡng, đừng quy ra phần trăm, đừng đem điểm
của câu hỏi này so với câu hỏi khác.

## Dùng nhanh từ dòng lệnh

```bash
python -m vnlegalagent.retrieval.cli --rerank
```

Gõ câu hỏi **có dấu**. Tokenizer của BM25 giữ nguyên dấu thanh, nên `vat lieu`
không khớp `vật liệu` — hỏi không dấu thì cả hai kênh cùng hỏng một lúc.

## Dùng trong code — năm bước, đúng thứ tự

```python
from vnlegalagent.contracts import (
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    SemanticRetrievalRequest,
)
from vnlegalagent.retrieval.document.service import retrieve_documents
from vnlegalagent.retrieval.semantic import (
    FINAL_TOP_K,
    chunk_ids_in_rank_order,
    doc_titles,
    parent_context_map,
    rerank_candidates,
    retrieve_hybrid_candidates,
    take_top,
)

# 1. Hai kênh + RRF -> 200 ứng viên. KHÔNG cắt ở đây.
candidates = await retrieve_hybrid_candidates(
    SemanticRetrievalRequest(query=question),
    embedder, semantic_store, lexical_store,
)

# 2. Lấy nguyên văn từ PostgreSQL, giữ nguyên thứ tự hạng.
evidence = await retrieve_documents(
    DocumentRetrievalRequest(
        action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
        chunk_ids=chunk_ids_in_rank_order(candidates),
    ),
    document_store,
)

# 3. Chấm lại. titles và contexts là BẮT BUỘC về mặt chất lượng.
candidates = await rerank_candidates(
    question, candidates, evidence.document_chunks, reranker,
    titles=doc_titles(evidence),
    contexts=await parent_context_map(evidence, document_store),
)

# 4. Giờ mới cắt xuống số trả về.
candidates = take_top(candidates, FINAL_TOP_K)

# 5. Lấy lại nguyên văn theo THỨ TỰ MỚI.
evidence = await retrieve_documents(
    DocumentRetrievalRequest(
        action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
        chunk_ids=chunk_ids_in_rank_order(candidates),
    ),
    document_store,
)
```

Không có `lexical_store` thì dùng `retrieve_semantic_candidates` thay cho
bước 1 — hệ chạy một kênh, kém hơn nhưng không hỏng. Không có `reranker` thì
bỏ bước 3 và 5.

## Hợp đồng bàn giao cho khâu tổng hợp câu trả lời

**20 điều khoản phẳng, theo thứ tự hạng.** Không gộp theo Điều: đã đo, gộp
cho 0,798 còn gói phẳng cho 0,841, vì 15,2% đáp án không nằm ở khoản đầu của
Điều.

**Thứ tự là một phần của hợp đồng.** `chunk_ids_in_rank_order` ra thứ tự nào
thì `get_chunks_by_ids` trả về đúng thứ tự đó. Sắp lại ở phía người nhận là
xoá kết quả chấm lại.

**Gói 20 không phải lúc nào cũng chứa đáp án — 15,3% số câu là không.** Đây
là con số đo được, không phải ước lượng. Khâu tổng hợp **phải** biết nói
"không tìm thấy căn cứ"; một hệ pháp lý bịa ra căn cứ thì tệ hơn là im lặng.
Phép đo end-to-end phải chấm cả khả năng này, nếu không thì một mô hình luôn
luôn trả lời sẽ trông đẹp hơn một mô hình trung thực.

**Chất lượng trong gói không đều.** Ở tầng A (điều khoản ngắn, phụ thuộc
phân cấp) R@10 là 0,700; ở tầng B là 0,938. Và vài điều khoản trong gói có
thể rất ngắn — kiểu *"Giải pháp và tổ chức thực hiện."* — tự chúng không trả
lời được gì. `hierarchy_path` của mỗi chunk cho biết nó nằm ở đâu; dùng nó
nếu cần lấy thêm ngữ cảnh.

## Bốn cách phá nó mà không có lỗi nào bật ra

Cả bốn đều làm hệ chạy bình thường, không ném lỗi, chỉ là kết quả kém đi.

| làm gì | mất gì |
|---|---|
| Quên truyền `titles` vào `rerank_candidates` | R@1 0,491 → 0,303 |
| Cắt xuống 20 **trước** khi chấm lại | Vứt đúng phần mà cross-encoder sinh ra để cứu |
| Thiếu chỉ mục BM25 | Trần lấy được@200 0,904 → 0,775 |
| So `score` với ngưỡng sau khi hợp nhất | Điểm RRF và logit không cùng thang với cosine |

Dấu hiệu kiểm tra nhanh cho cái thứ ba: dòng tiến trình của CLI ở bước
`qdrant` phải ghi `(vector + BM25)`.

## Cấu hình

| | |
|---|---|
| Chỉ mục BM25 | `data/bm25` theo mặc định; `VNLEGAL_BM25_DIR` để đổi chỗ |
| Dựng chỉ mục | `python database/bm25/build_index.py` |
| Tắt kênh BM25 | `--no-bm25` |
| Độ sâu ứng viên | 200, hằng số, **không** cho LLM chọn |
| Số trả về | `FINAL_TOP_K = 20` |

Độ sâu là quyết định về chi phí hệ thống, không phải về nội dung câu hỏi —
model không có tín hiệu nào để chọn con số đó tốt hơn một hằng số, vì nó
không bao giờ biết lựa chọn của mình có tìm ra đáp án hay không.

## Sửa gì thì chạy lại gì

```bash
python -m pytest tests -q                        # vài giây
python experiments/fullscale/verify_src.py       # ~50 phút, 1.000 câu
```

Bộ kiểm thử chứng minh từng mảnh đúng như thiết kế. Nó **không** chứng minh
cả đường ống ra đúng số — chỉ `verify_src.py` làm được việc đó. Đụng vào
chuỗi đưa cho cross-encoder, vào tokenizer, vào trọng số RRF, hay vào cách
dựng chỉ mục thì phải chạy lại nó.
