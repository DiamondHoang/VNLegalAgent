# Legal Document Retrieval Agent [ladder] — kết quả test

- Thời điểm chạy: 2026-11-27T21:24:48 (2.2 giây)
- Model (theo .env): **không dùng LLM**
- Tập test: `dataset/agent-tests/legal_document_retrieval.json` (21 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_legal_document_retrieval.py`
- Cấu hình (.env): `LEGAL_DOCUMENT_RETRIEVAL_MODE=ladder`, `POSTGRES_DB=vnla_full`, `TEST_CONCURRENCY=3`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| mode | ladder |
| all.n | 21 |
| all.doc_ok | 21 |
| all.tool_ok | 21 |
| all.avg_ms | 105 |
| all.precision | 0.9444 |
| all.recall | 1 |
| all.f1 | 0.9603 |
| all.exact_set | 0.9048 |
| all.n_documents | 1.143 |
| all.case_ok | 19 |
| all.avg_tool_refusals | 0 |
| all.rung_ok | 21 |
| all.rung_ok_n | 21 |
| groups.A_tra_tai_lieu.n | 7 |
| groups.A_tra_tai_lieu.doc_ok | 7 |
| groups.A_tra_tai_lieu.tool_ok | 7 |
| groups.A_tra_tai_lieu.avg_ms | 35 |
| groups.A_tra_tai_lieu.precision | 1 |
| groups.A_tra_tai_lieu.recall | 1 |
| groups.A_tra_tai_lieu.f1 | 1 |
| groups.A_tra_tai_lieu.exact_set | 1 |
| groups.A_tra_tai_lieu.n_documents | 1 |
| groups.A_tra_tai_lieu.case_ok | 7 |
| groups.A_tra_tai_lieu.avg_tool_refusals | 0 |
| groups.A_tra_tai_lieu.rung_ok | 7 |
| groups.A_tra_tai_lieu.rung_ok_n | 7 |
| groups.B_tieu_de_mo_rong.n | 14 |
| groups.B_tieu_de_mo_rong.doc_ok | 14 |
| groups.B_tieu_de_mo_rong.tool_ok | 14 |
| groups.B_tieu_de_mo_rong.avg_ms | 140 |
| groups.B_tieu_de_mo_rong.precision | 0.9167 |
| groups.B_tieu_de_mo_rong.recall | 1 |
| groups.B_tieu_de_mo_rong.f1 | 0.9405 |
| groups.B_tieu_de_mo_rong.exact_set | 0.8571 |
| groups.B_tieu_de_mo_rong.n_documents | 1.214 |
| groups.B_tieu_de_mo_rong.case_ok | 12 |
| groups.B_tieu_de_mo_rong.avg_tool_refusals | 0 |
| groups.B_tieu_de_mo_rong.rung_ok | 14 |
| groups.B_tieu_de_mo_rong.rung_ok_n | 14 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
