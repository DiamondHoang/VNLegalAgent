# Đề xuất bảng kết quả cho paper

Dựa trên 7 paper tham khảo và bộ `dataset/e2e/e2e_240.jsonl` (240 câu).

## 1. Cách các paper tham khảo đánh giá

| Paper | Đánh giá gì | Cách trình bày |
|---|---|---|
| SBV-LawGraph | Retrieval, ALQAC2025 (729 câu) và SBV (840 câu) | Bảng R@1/2/5/10/20, MRR@2, P@2, F2@2 so với BM25, Naive RAG, Advanced RAG; phân tích theo loại đáp án; quét ngưỡng cosine |
| LAURA | Retrieval (P/R/F2), ablation theo cấu hình agent, đối chiếu leaderboard ALQAC | Bảng retriever, bảng ablation (LAURA-1T...), số câu đúng theo loại câu hỏi |
| Legal-BERT + ReAct | 30 câu, luật sư chấm mù so với GPT-4o | Correctness, Citation Accuracy, Contextual Relevance (0/1); phân loại trích dẫn 5 mức; case study |
| L-MARS | Độ đúng, độ trung thực trích dẫn, thời gian | Ablation Simple Mode vs Multi-Turn (judge); accuracy bão hòa nên citation faithfulness mới phân biệt được |
| LegalAgentBench | Agent dùng công cụ, 300 task, 6 loại | Success Rate, Process Rate, BERT-Score, số token; bảng theo phương pháp và theo loại task |
| VLegalKMaps | Truy vấn trên ontology | Số truy vấn thành công theo loại (khái niệm 83%, mức phạt 76%) |
| Vietnamese Legal Ontology | Chất lượng đồ thị, không có benchmark QA | Thống kê trích dẫn grounding: 36% trích dẫn đã hết hiệu lực, 2.525 trỏ sai nội dung, 2.520 đổi phiên bản |

**Khoảng trống:** chưa paper nào đo xử lý văn bản sửa đổi/bổ sung/thay thế ("điều khoản này hiện hành thế nào"). Đây là điểm mới của hệ thống. Paper Ontology chứng minh vấn đề tồn tại (36% trích dẫn lỗi thời) nhưng chưa có hệ thống giải quyết; dùng làm động cơ nghiên cứu.

## 2. Dataset e2e_240 hiện có

| Chiều | Phân bố |
|---|---|
| Category (10 nhóm) | hybrid_single 90, doc_single 37, hybrid_single_local 28, seed_single_provision 10, hybrid_multiple 23, doc_multiple 10, hybrid_changed 6, doc_changed 17, hybrid_changed_pair 14, doc_changed_pair 5 |
| Category (gộp 3 loại) | một điều khoản 165 (hybrid_single, doc_single, hybrid_single_local, seed_single_provision); nhiều điều khoản 33 (hybrid_multiple, doc_multiple); nguồn có thay đổi 42 (hybrid_changed, doc_changed, và 19 câu `*_changed_pair` hỏi cùng một câu ở 2 mốc ngày) |
| Domain | lao động 55, thuế 45, đất đai 42, doanh nghiệp 41, xử phạt hành chính 31, môi trường 26 |
| Difficulty | easy 165, medium 49, hard 26 (lệch về easy) |
| Route | HYBRID_RETRIEVAL 168 (70%), LEGAL_DOCUMENT_RETRIEVAL 72 (30%) |

Trường mỗi câu: `reference_doc_ids`, `reference_context_ids`, `required_evidence_groups`, `expected_validity`, `as_of_date`, `groundtruth`, `related_doc_count`.

Lưu ý về bản v3 hiện tại (số liệu đếm trực tiếp từ `dataset/e2e/e2e_240.jsonl`):
- Câu hybrid là câu tình huống không nêu tên văn bản/Điều/Khoản; câu hỏi không hỏi trực tiếp về hiệu lực, quan hệ sửa đổi do hệ thống tự tìm. `as_of_date` là ngày hỏi giả định.
- **Trường `expected_validity` của `dataset/e2e/e2e_240.jsonl` được gán đủ 240 câu** (trước đó rỗng): 204 còn hiệu lực, 35 hết hiệu lực một phần, 1 hết hiệu lực toàn bộ; mỗi câu một nhãn cho văn bản gốc, dạng `{doc_id: trạng thái}`. Nhãn suy luận từ dữ liệu gốc (ngày hiệu lực/hết hiệu lực trong Postgres và quan hệ sửa đổi, bãi bỏ, thay thế trong Neo4j) theo quy tắc ghi trong `backend/scripts/experiments/label_validity.py`, không lấy từ đầu ra của hệ thống nào; do một người gán (Claude), chưa có chuyên gia pháp lý duyệt.
- 218/240 câu có `related_doc_count` > 0 (lớn nhất 257); 45 câu có hơn một nhóm bằng chứng (`required_evidence_groups`).
- Chỉ 42/240 câu (~17%) có thay đổi nguồn (hạn chế của kho: chỉ ghép được ít cặp cũ/mới sạch). Câu hỏi và đáp án do Claude viết, chưa có chuyên gia pháp lý duyệt; ghi vào mục hạn chế.

## 3. Bảng kết quả đề xuất

**Bảng 1. Thống kê dataset.** Phân bố ở mục 2, thêm số câu có chuỗi sửa đổi (`related_doc_count` > 0: 218/240), số câu có thay đổi nguồn (42/240) và phân bố nhãn hiệu lực (240 câu có nhãn: 204 còn hiệu lực, 35 một phần, 1 toàn bộ; tỉ lệ nền "luôn trả còn hiệu lực" là 204/240 = 0,85).

**Bảng 2. Kết quả chính end-to-end (240 câu).** Bộ metric chốt gồm 6 chỉ số. Quy ước chung: câu `failed`/`error` tính 0 ở mọi metric (riêng thời gian giữ số đo thật) và vẫn nằm trong mẫu số 240. 

| Hệ thống | Answer Correctness | Citation Accuracy | Validity Accuracy | Hit@5 | Context Recall | Thời gian TB (giây/câu) | Nhỏ nhất (giây) | Lớn nhất (giây) |
|---|---|---|---|---|---|---|---|---|
| BM25 + LLM | 0,669 | 0,192 | 0,812 | 0,771 | 0,729 | 12,0 | 3,1 | 38,2 |
| Naive RAG (dense) | 0,661 | 0,163 | 0,758 | 0,700 | 0,715 | 16,1 | 3,1 | 129,7 |
| Hybrid RAG (BM25 + dense, không rerank) | 0,698 | 0,138 | 0,792 | 0,800 | 0,805 | 18,0 | 4,9 | 57,9 |
| Agentic RAG (SQL + vector, không đồ thị) | 0,632 | 0,229 | 0,717 | 0,562 | 0,682 | 132,6 | 14,3 | 417,1 |
| Agentic RAG + đồ thị (SQL + vector + Neo4j) | 0,630 | 0,229 | 0,654 | 0,521 | 0,634 | 224,9 | 17,3 | 729,6 |
| **Hệ thống của chúng tôi (Multi-agent, top 20, không rerank)** | **0,784** | **0,512** | **0,958** | **0,750** | **0,866** | 104,3 | 7,2 | 743,8 |

Đã đo (run_1, 240 câu, model NVIDIA nemotron-3.5-lightning-30b-a3b, chạy ngày 04-05/12/2026 với kênh BM25 cục bộ `bm25_title`, k1 = 0,9, b = 1,0, RRF 1:1 k = 20, độ sâu ứng viên 200): Answer Correctness chấm tay (xem `results/grading/claude/summary.md`), Citation Accuracy, Validity Accuracy, Hit@5, Context Recall, thời gian. Hit@5 của hệ thống chúng tôi lấy từ bước Hybrid Retrieval. Thời gian bổ sung (giây/câu): trung vị 11,5 / 14,8 / 17,4 / 97,0 / 195,1 / 71,0 và P95 20,9 / 25,9 / 29,7 / 328,2 / 497,2 / 327,8 theo thứ tự các hàng. Validity Accuracy nhóm 42 câu có thay đổi nguồn: 0,357 / 0,214 / 0,262 / 0,262 / 0,262 / 0,976. Thời gian gồm cả thời gian chờ giới hạn tốc độ NVIDIA nên cao hơn nhiều so với số đo cũ; chỉ so sánh tương đối giữa các hệ thống.

Định nghĩa các metric (script tương ứng trong `backend/scripts/experiments/`):
- **Answer Correctness** (`claude_grading.py`, chấm tay tuần tự): theo công thức của RAGAS `AnswerCorrectness` = 0,75 × điểm factual (F1 của TP/FP/FN giữa các nhận định của câu trả lời và đáp án chuẩn; mỗi nhận định thừa so với đáp án là FP, trả lời "không tìm thấy" hoặc sai văn bản tính 1 FP cùng FN các nhận định của đáp án) + 0,25 × cosine embedding bge-m3 chạy local. Không dùng thư viện RAGAS hay LLM-judge: TP/FP/FN do người chấm (Claude) phân loại từng câu, lệch so với LLM-judge ước tính vài phần trăm.
- **Citation Accuracy** (`citation_accuracy.py`): mỗi câu 0/1, được 1 khi mọi đoạn được trích đều là đoạn chuẩn (theo `chunk_id`); trích thừa hoặc sai, hoặc không trích dẫn thì 0 (mức *exact* trong phân loại 5 mức exact/partial/same_doc/wrong/none). Có khoảng tin cậy 95% bootstrap.
- **Validity Accuracy** (`validity_accuracy.py`): trạng thái hiệu lực hệ thống nêu cho văn bản gốc tại ngày hỏi có khớp nhãn không; không nêu trạng thái thì tính sai. Áp dụng cho cả 6 hệ thống: prompt của ba baseline RAG có thêm mục thông tin văn bản (doc_id, ngày ban hành, ngày có hiệu lực, ngày hết hiệu lực, tình trạng hiện tại) và trường `document_validity`, đúng các trường Agentic RAG đọc được. Báo riêng nhóm 42 câu có thay đổi nguồn vì tỉ lệ nền 0,85 làm điểm toàn bộ khó phân biệt.
- **Hit@k** (`retrieval_metrics.py`, k = 1, 5, 20): tỉ lệ câu có ít nhất một đoạn chuẩn trong k đoạn đầu. Với hệ thống của chúng tôi dùng thứ hạng của bước Hybrid Retrieval (cùng top-20 với Naive/Hybrid RAG). Agentic RAG không có một bảng xếp hạng duy nhất (danh sách là các đoạn đã đọc theo thứ tự xuất hiện) nên Hit@k của nó chỉ mang tính gần đúng.
- **Context Recall** (`retrieval_metrics.py`): trung bình theo câu của tỉ lệ nhóm bằng chứng bắt buộc (`required_evidence_groups`) có ít nhất một đoạn được truy xuất; báo kèm số đoạn trung bình mỗi câu (các baseline RAG đúng 20, hệ thống của chúng tôi nhiều hơn sau bước gộp bằng chứng).
- **Thời gian xử lý** (`latency.py`): trung bình, trung vị, P95, nhỏ nhất, lớn nhất của `duration_ms` mỗi câu. Là thời gian thực khi chạy song song 2 câu, gồm cả thời gian chờ giới hạn tốc độ và thử lại, nên chỉ so sánh tương đối giữa các hệ thống.

Đã bỏ: MRR (Agentic RAG không có bảng xếp hạng duy nhất nên không so công bằng, Hit@k thay thế), điểm do Claude chấm tay, BLEU/ROUGE (đo trùng từ, không phản ánh sai số liệu trong văn bản pháp luật), baseline LLM thuần (câu hỏi sinh từ chính kho văn bản nên so với LLM không truy xuất không có ý nghĩa).

Hạn chế: nhãn dataset và nhãn hiệu lực do một người gán (Claude), chưa có chuyên gia pháp lý duyệt; nhãn hiệu lực và Temporal Validity Engine dùng chung nguồn dữ liệu nên Validity Accuracy của hệ thống chính là kiểm tra triển khai, không phải bằng chứng độc lập về hiệu lực pháp lý; LLM-judge là model do NVIDIA cung cấp; cải tiến e2e được thiết kế sau khi xem lỗi trên chính bộ 240 câu.
