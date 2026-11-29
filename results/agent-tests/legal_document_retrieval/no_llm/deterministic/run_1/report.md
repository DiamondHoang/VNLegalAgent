# Legal Document Retrieval Agent [deterministic] — kết quả test

- Thời điểm chạy: 2026-11-27T21:24:45 (3.0 giây)
- Model (theo .env): **không dùng LLM**
- Tập test: `dataset/agent-tests/legal_document_retrieval.json` (84 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_legal_document_retrieval.py`
- Cấu hình (.env): `LEGAL_DOCUMENT_RETRIEVAL_MODE=deterministic`, `POSTGRES_DB=vnla_full`, `TEST_CONCURRENCY=3`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| mode | deterministic |
| all.n | 84 |
| all.doc_ok | 7 |
| all.tool_ok | 42 |
| all.avg_ms | 34 |
| all.precision | 0.0833 |
| all.recall | 0.0833 |
| all.f1 | 0.0833 |
| all.exact_set | 0.0833 |
| all.n_documents | 0.0833 |
| all.case_ok | 0 |
| all.avg_tool_refusals | 0 |
| all.rung_ok | 0 |
| all.rung_ok_n | 21 |
| all.filters_ok | 0 |
| all.filters_ok_n | 14 |
| all.metadata_ok | 0 |
| all.metadata_ok_n | 14 |
| all.chunk_ok | 0 |
| all.chunk_ok_n | 28 |
| groups.A_tra_tai_lieu.n | 14 |
| groups.A_tra_tai_lieu.doc_ok | 7 |
| groups.A_tra_tai_lieu.tool_ok | 14 |
| groups.A_tra_tai_lieu.avg_ms | 34 |
| groups.A_tra_tai_lieu.precision | 0.5 |
| groups.A_tra_tai_lieu.recall | 0.5 |
| groups.A_tra_tai_lieu.f1 | 0.5 |
| groups.A_tra_tai_lieu.exact_set | 0.5 |
| groups.A_tra_tai_lieu.n_documents | 0.5 |
| groups.A_tra_tai_lieu.case_ok | 0 |
| groups.A_tra_tai_lieu.avg_tool_refusals | 0 |
| groups.A_tra_tai_lieu.rung_ok | 0 |
| groups.A_tra_tai_lieu.rung_ok_n | 7 |
| groups.B_tieu_de_mo_rong.n | 14 |
| groups.B_tieu_de_mo_rong.doc_ok | 0 |
| groups.B_tieu_de_mo_rong.tool_ok | 14 |
| groups.B_tieu_de_mo_rong.avg_ms | 31 |
| groups.B_tieu_de_mo_rong.precision | 0 |
| groups.B_tieu_de_mo_rong.recall | 0 |
| groups.B_tieu_de_mo_rong.f1 | 0 |
| groups.B_tieu_de_mo_rong.exact_set | 0 |
| groups.B_tieu_de_mo_rong.n_documents | 0 |
| groups.B_tieu_de_mo_rong.case_ok | 0 |
| groups.B_tieu_de_mo_rong.avg_tool_refusals | 0 |
| groups.B_tieu_de_mo_rong.rung_ok | 0 |
| groups.B_tieu_de_mo_rong.rung_ok_n | 14 |
| groups.C_loc_metadata.n | 14 |
| groups.C_loc_metadata.doc_ok | 0 |
| groups.C_loc_metadata.tool_ok | 14 |
| groups.C_loc_metadata.avg_ms | 34 |
| groups.C_loc_metadata.precision | 0 |
| groups.C_loc_metadata.recall | 0 |
| groups.C_loc_metadata.f1 | 0 |
| groups.C_loc_metadata.exact_set | 0 |
| groups.C_loc_metadata.n_documents | 0 |
| groups.C_loc_metadata.case_ok | 0 |
| groups.C_loc_metadata.avg_tool_refusals | 0 |
| groups.C_loc_metadata.filters_ok | 0 |
| groups.C_loc_metadata.filters_ok_n | 14 |
| groups.D_metadata_nhieu_van_ban.n | 14 |
| groups.D_metadata_nhieu_van_ban.doc_ok | 0 |
| groups.D_metadata_nhieu_van_ban.tool_ok | 0 |
| groups.D_metadata_nhieu_van_ban.avg_ms | 34 |
| groups.D_metadata_nhieu_van_ban.precision | 0 |
| groups.D_metadata_nhieu_van_ban.recall | 0 |
| groups.D_metadata_nhieu_van_ban.f1 | 0 |
| groups.D_metadata_nhieu_van_ban.exact_set | 0 |
| groups.D_metadata_nhieu_van_ban.n_documents | 0 |
| groups.D_metadata_nhieu_van_ban.case_ok | 0 |
| groups.D_metadata_nhieu_van_ban.avg_tool_refusals | 0 |
| groups.D_metadata_nhieu_van_ban.metadata_ok | 0 |
| groups.D_metadata_nhieu_van_ban.metadata_ok_n | 14 |
| groups.E_nhieu_dieu.n | 14 |
| groups.E_nhieu_dieu.doc_ok | 0 |
| groups.E_nhieu_dieu.tool_ok | 0 |
| groups.E_nhieu_dieu.avg_ms | 34 |
| groups.E_nhieu_dieu.precision | 0 |
| groups.E_nhieu_dieu.recall | 0 |
| groups.E_nhieu_dieu.f1 | 0 |
| groups.E_nhieu_dieu.exact_set | 0 |
| groups.E_nhieu_dieu.n_documents | 0 |
| groups.E_nhieu_dieu.case_ok | 0 |
| groups.E_nhieu_dieu.avg_tool_refusals | 0 |
| groups.E_nhieu_dieu.chunk_ok | 0 |
| groups.E_nhieu_dieu.chunk_ok_n | 14 |
| groups.F_dieu_va_tu_khoa.n | 14 |
| groups.F_dieu_va_tu_khoa.doc_ok | 0 |
| groups.F_dieu_va_tu_khoa.tool_ok | 0 |
| groups.F_dieu_va_tu_khoa.avg_ms | 37 |
| groups.F_dieu_va_tu_khoa.precision | 0 |
| groups.F_dieu_va_tu_khoa.recall | 0 |
| groups.F_dieu_va_tu_khoa.f1 | 0 |
| groups.F_dieu_va_tu_khoa.exact_set | 0 |
| groups.F_dieu_va_tu_khoa.n_documents | 0 |
| groups.F_dieu_va_tu_khoa.case_ok | 0 |
| groups.F_dieu_va_tu_khoa.avg_tool_refusals | 0 |
| groups.F_dieu_va_tu_khoa.chunk_ok | 0 |
| groups.F_dieu_va_tu_khoa.chunk_ok_n | 14 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
