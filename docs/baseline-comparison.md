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
| Category (13 nhóm) | hybrid_changed_pair 40, doc_changed_pair 37, hybrid_multiple 20, hybrid_multi_hard 20, doc_multiple 20, hybrid_changed_chain 20, doc_multi_hard 20, doc_changed_chain 20, doc_single 18, hybrid_single 12, hybrid_single_local 8, doc_changed 3, seed_single_provision 2 |
| Category (gộp 3 loại) | một điều khoản 40 (`hybrid_single`, `doc_single`, `hybrid_single_local`, `seed_single_provision`); nhiều điều khoản 80 (`hybrid_multiple`, `doc_multiple`, `hybrid_multi_hard`, `doc_multi_hard`); nguồn có thay đổi 120 (các nhóm `*_changed*`: `*_changed_pair` 77, `*_changed_chain` 40, `doc_changed` 3) |
| Domain | lao động 66, đất đai 42, thuế 39, doanh nghiệp 37, xử phạt hành chính 30, môi trường 26 |
| Difficulty | easy 80, medium 80, hard 80 |
| Route dự kiến (`expected_route`) | `HYBRID_RETRIEVAL` 120 (50%), `LEGAL_DOCUMENT_RETRIEVAL` 120 (50%) |

Bộ dữ liệu có 202 câu hỏi khác nhau; một số câu được đánh giá ở nhiều ngày tham chiếu (`as_of_date`) khác nhau.

Trường mỗi câu: `reference_doc_ids`, `reference_context_ids`, `required_evidence_groups`, `expected_validity`, `as_of_date`, `groundtruth`, `related_doc_count`.

Lưu ý về bộ dữ liệu hiện tại (số liệu đếm trực tiếp từ `dataset/e2e/e2e_240.jsonl`):
- Câu hybrid là câu tình huống không nêu tên văn bản/Điều/Khoản; câu hỏi không hỏi trực tiếp về hiệu lực, quan hệ sửa đổi do hệ thống tự tìm. `as_of_date` là ngày hỏi giả định.
- **Trường `expected_validity` của `dataset/e2e/e2e_240.jsonl` được gán đủ 240 câu** (trước đó rỗng): 156 còn hiệu lực, 76 hết hiệu lực một phần, 8 hết hiệu lực toàn bộ; mỗi câu một nhãn cho văn bản gốc, dạng `{doc_id: trạng thái}`. Nhãn suy luận từ dữ liệu gốc (ngày hiệu lực/hết hiệu lực trong Postgres và quan hệ sửa đổi, bãi bỏ, thay thế trong Neo4j) theo quy tắc ghi trong `backend/scripts/experiments/label_validity.py`, không lấy từ đầu ra của hệ thống nào; do một người gán (Claude), chưa có chuyên gia pháp lý duyệt.
- 232/240 câu có `related_doc_count` > 0 (lớn nhất 210); 160 câu có hơn một nhóm bằng chứng (`required_evidence_groups`).
- 120/240 câu (50%) có thay đổi nguồn (cặp sửa đổi và chuỗi sửa đổi nhiều bước). Câu hỏi và đáp án do Claude viết, chưa có chuyên gia pháp lý duyệt; ghi vào mục hạn chế.

## 3. Bảng kết quả đề xuất

**Bảng 1. Thống kê dataset.** Phân bố ở mục 2, thêm số câu có chuỗi sửa đổi (`related_doc_count` > 0: 232/240), số câu có thay đổi nguồn (120/240) và phân bố nhãn hiệu lực (240 câu có nhãn: 156 còn hiệu lực, 76 một phần, 8 toàn bộ; tỉ lệ nền "luôn trả còn hiệu lực" là 156/240 = 0,65).

**Bảng 2. Kết quả chính end-to-end (240 câu).** Bộ metric chốt gồm 5 chỉ số. Quy ước chung: câu `failed`/`error` tính 0 ở mọi metric (riêng thời gian giữ số đo thật) và vẫn nằm trong mẫu số 240.

| Hệ thống | Answer Correctness | Citation Accuracy | Validity Accuracy | Context Recall | Thời gian TB (giây/câu) | Nhỏ nhất (giây) | Lớn nhất (giây) |
|---|---|---|---|---|---|---|---|
| BM25 + LLM | 0,612 | 0,242 | 0,625 | 0,620 | 5,0 | 1,4 | 93,2 |
| Naive RAG (dense) | 0,618 | 0,221 | 0,588 | 0,610 | 4,8 | 1,2 | 33,4 |
| Hybrid RAG (BM25 + dense, không rerank) | 0,666 | 0,296 | 0,617 | 0,704 | 5,1 | 1,7 | 85,1 |
| Agentic RAG (SQL + vector, không đồ thị) | 0,636 | 0,300 | 0,604 | 0,562 | 21,5 | 8,5 | 131,1 |
| Agentic RAG + đồ thị (SQL + vector + Neo4j) | 0,557 | 0,233 | 0,683 | 0,449 | 30,0 | 9,7 | 178,8 |
| **Hệ thống của chúng tôi (Multi-agent, top 20, không rerank)** | **0,703** | **0,454** | **0,933** | **0,859** | 165,3 | 6,1 | 1206,3 |

Đã đo (run_1, 240 câu, model NVIDIA nemotron-3.5-lightning-30b-a3b, baseline chạy ngày 14/12/2026, hệ thống của chúng tôi chạy lại ngày 27/12/2026 với prompt định tuyến `zero_shot_rules`; kênh BM25 cục bộ `bm25_title`, k1 = 0,9, b = 1,0, RRF 1:1 k = 20, độ sâu ứng viên 200): Answer Correctness chấm tay (xem `results/grading/claude/summary.md`), Citation Accuracy, Validity Accuracy, Context Recall, thời gian. Thời gian bổ sung (giây/câu): trung vị 3,8 / 3,9 / 4,2 / 19,5 / 27,3 / 100,6 và P95 8,7 / 11,2 / 9,6 / 34,2 / 63,9 / 551,5 theo thứ tự các hàng. Validity Accuracy nhóm 120 câu có thay đổi nguồn (các nhóm `*_changed*`): 0,258 / 0,208 / 0,242 / 0,275 / 0,500 / 0,933; nhóm 120 câu còn lại: 0,992 / 0,967 / 0,992 / 0,933 / 0,867 / 0,933. e2e có đuôi thời gian dài (P95 551,5 giây, lớn nhất 1206,3 giây) do vòng thử lại của các agent và thời gian chờ giới hạn tốc độ; chỉ so sánh tương đối giữa các hệ thống.

Lưu ý khi đọc hàng của hệ thống chúng tôi:
- **Answer Correctness chưa cùng tiêu chuẩn đếm với baseline.** Hàng này được chấm lại ngày 27/12/2026: tách từng nhận định và tính mỗi ý thừa là một FP. Năm baseline vẫn theo lượt chấm trước, vốn gộp nhiều ý thừa thành một FP. Trên 223 câu trả lời của hệ thống được đếm theo cả hai cách, đếm chặt cho 0,706 còn đếm gộp cho 0,745. Cần chấm lại baseline theo cùng cách trước khi kết luận về khoảng cách.
- **Run được chạy tiếp nhiều lần.** Lượt đầu có 223/240 câu trả lời. 17 câu còn lại (hết thời gian chờ API, vượt hạn mức, lỗi công cụ, hoặc không có câu trả lời đủ căn cứ) được chạy lại: 14 câu có câu trả lời sau khi tăng thời gian chờ của agent từ 5 lên 60 giây và sửa lỗi công cụ; 3 câu còn lại (040, 051, 197) có câu trả lời sau khi sửa bước tìm theo số hiệu và bước đối chiếu trích dẫn. Các câu đã có câu trả lời không chạy lại, nên kết quả có thể hơi lạc quan so với một lượt chạy mới hoàn toàn.

Định nghĩa các metric (script tương ứng trong `backend/scripts/experiments/`):
- **Answer Correctness** (`claude_grading.py`, chấm tay tuần tự): theo công thức của RAGAS `AnswerCorrectness` = 0,75 × điểm factual (F1 của TP/FP/FN giữa các nhận định của câu trả lời và đáp án chuẩn; mỗi nhận định thừa so với đáp án là FP, trả lời "không tìm thấy" hoặc sai văn bản tính 1 FP cùng FN các nhận định của đáp án) + 0,25 × cosine embedding bge-m3 chạy local. Không dùng thư viện RAGAS hay LLM-judge: TP/FP/FN do người chấm (Claude) phân loại từng câu, lệch so với LLM-judge ước tính vài phần trăm.
- **Citation Accuracy** (`citation_accuracy.py`): mỗi câu 0/1, được 1 khi mọi đoạn được trích đều là đoạn chuẩn (theo `chunk_id`); trích thừa hoặc sai, hoặc không trích dẫn thì 0 (mức *exact* trong phân loại 5 mức exact/partial/same_doc/wrong/none). Có khoảng tin cậy 95% bootstrap.
- **Validity Accuracy** (`validity_accuracy.py`): trạng thái hiệu lực hệ thống nêu cho văn bản gốc tại ngày hỏi có khớp nhãn không; không nêu trạng thái thì tính sai. Áp dụng cho cả 6 hệ thống: prompt của ba baseline RAG có thêm mục thông tin văn bản (doc_id, ngày ban hành, ngày có hiệu lực, ngày hết hiệu lực, tình trạng hiện tại) và trường `document_validity`, đúng các trường Agentic RAG đọc được. Báo riêng nhóm 120 câu có thay đổi nguồn vì tỉ lệ nền "luôn trả còn hiệu lực" là 0,65 (156/240) và nhóm không thay đổi gần như luôn đúng.
- **Context Recall** (`retrieval_metrics.py`): trung bình theo câu của tỉ lệ nhóm bằng chứng bắt buộc (`required_evidence_groups`) có ít nhất một đoạn được truy xuất; báo kèm số đoạn trung bình mỗi câu (các baseline RAG đúng 20, hệ thống của chúng tôi nhiều hơn sau bước gộp bằng chứng).
- **Thời gian xử lý** (`latency.py`): trung bình, trung vị, P95, nhỏ nhất, lớn nhất của `duration_ms` mỗi câu. Là thời gian thực khi chạy song song (baseline 3 câu, hệ thống của chúng tôi 2–3 câu), gồm cả thời gian chờ giới hạn tốc độ và thử lại, nên chỉ so sánh tương đối giữa các hệ thống.

Đã bỏ: MRR (Agentic RAG không có bảng xếp hạng duy nhất nên không so công bằng), điểm do Claude chấm tay, BLEU/ROUGE (đo trùng từ, không phản ánh sai số liệu trong văn bản pháp luật), baseline LLM thuần (câu hỏi sinh từ chính kho văn bản nên so với LLM không truy xuất không có ý nghĩa).

Hạn chế: nhãn dataset và nhãn hiệu lực do một người gán (Claude), chưa có chuyên gia pháp lý duyệt; nhãn hiệu lực và Temporal Validity Engine dùng chung nguồn dữ liệu nên Validity Accuracy của hệ thống chính là kiểm tra triển khai, không phải bằng chứng độc lập về hiệu lực pháp lý; LLM-judge là model do NVIDIA cung cấp; cải tiến e2e được thiết kế sau khi xem lỗi trên chính bộ 240 câu.
