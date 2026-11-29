# Legal Document Retrieval Agent [agent] — kết quả test

- Thời điểm chạy: 2026-11-27T21:24:50 (195.9 giây)
- Model (theo .env): **LLM_PROVIDER=nvidia, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/agent-tests/legal_document_retrieval.json` (84 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_legal_document_retrieval.py`
- Cấu hình (.env): `LEGAL_DOCUMENT_RETRIEVAL_MODE=agent`, `POSTGRES_DB=vnla_full`, `TEST_CONCURRENCY=3`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| mode | agent |
| all.n | 84 |
| all.doc_ok | 76 |
| all.tool_ok | 84 |
| all.avg_ms | 6568 |
| all.precision | 0.911 |
| all.recall | 0.926 |
| all.f1 | 0.9097 |
| all.exact_set | 0.869 |
| all.n_documents | 3.548 |
| all.case_ok | 69 |
| all.avg_model_tool_calls | 2.83 |
| all.avg_model_tool_rounds | 2.92 |
| all.avg_tool_refusals | 0.06 |
| all.rung_ok | 18 |
| all.rung_ok_n | 21 |
| all.filters_ok | 7 |
| all.filters_ok_n | 14 |
| all.metadata_ok | 14 |
| all.metadata_ok_n | 14 |
| all.chunk_ok | 23 |
| all.chunk_ok_n | 28 |
| groups.A_tra_tai_lieu.n | 14 |
| groups.A_tra_tai_lieu.doc_ok | 14 |
| groups.A_tra_tai_lieu.tool_ok | 14 |
| groups.A_tra_tai_lieu.avg_ms | 2122 |
| groups.A_tra_tai_lieu.precision | 1 |
| groups.A_tra_tai_lieu.recall | 1 |
| groups.A_tra_tai_lieu.f1 | 1 |
| groups.A_tra_tai_lieu.exact_set | 1 |
| groups.A_tra_tai_lieu.n_documents | 1 |
| groups.A_tra_tai_lieu.case_ok | 14 |
| groups.A_tra_tai_lieu.avg_model_tool_calls | 0.86 |
| groups.A_tra_tai_lieu.avg_model_tool_rounds | 0.86 |
| groups.A_tra_tai_lieu.avg_tool_refusals | 0 |
| groups.A_tra_tai_lieu.rung_ok | 7 |
| groups.A_tra_tai_lieu.rung_ok_n | 7 |
| groups.B_tieu_de_mo_rong.n | 14 |
| groups.B_tieu_de_mo_rong.doc_ok | 14 |
| groups.B_tieu_de_mo_rong.tool_ok | 14 |
| groups.B_tieu_de_mo_rong.avg_ms | 5252 |
| groups.B_tieu_de_mo_rong.precision | 0.9643 |
| groups.B_tieu_de_mo_rong.recall | 1 |
| groups.B_tieu_de_mo_rong.f1 | 0.9762 |
| groups.B_tieu_de_mo_rong.exact_set | 0.9286 |
| groups.B_tieu_de_mo_rong.n_documents | 1.071 |
| groups.B_tieu_de_mo_rong.case_ok | 11 |
| groups.B_tieu_de_mo_rong.avg_model_tool_calls | 2 |
| groups.B_tieu_de_mo_rong.avg_model_tool_rounds | 2.14 |
| groups.B_tieu_de_mo_rong.avg_tool_refusals | 0.14 |
| groups.B_tieu_de_mo_rong.rung_ok | 11 |
| groups.B_tieu_de_mo_rong.rung_ok_n | 14 |
| groups.C_loc_metadata.n | 14 |
| groups.C_loc_metadata.doc_ok | 10 |
| groups.C_loc_metadata.tool_ok | 14 |
| groups.C_loc_metadata.avg_ms | 7484 |
| groups.C_loc_metadata.precision | 0.68 |
| groups.C_loc_metadata.recall | 0.7347 |
| groups.C_loc_metadata.f1 | 0.6605 |
| groups.C_loc_metadata.exact_set | 0.5714 |
| groups.C_loc_metadata.n_documents | 13.29 |
| groups.C_loc_metadata.case_ok | 7 |
| groups.C_loc_metadata.avg_model_tool_calls | 2.29 |
| groups.C_loc_metadata.avg_model_tool_rounds | 2.43 |
| groups.C_loc_metadata.avg_tool_refusals | 0.14 |
| groups.C_loc_metadata.filters_ok | 7 |
| groups.C_loc_metadata.filters_ok_n | 14 |
| groups.D_metadata_nhieu_van_ban.n | 14 |
| groups.D_metadata_nhieu_van_ban.doc_ok | 14 |
| groups.D_metadata_nhieu_van_ban.tool_ok | 14 |
| groups.D_metadata_nhieu_van_ban.avg_ms | 6074 |
| groups.D_metadata_nhieu_van_ban.precision | 1 |
| groups.D_metadata_nhieu_van_ban.recall | 1 |
| groups.D_metadata_nhieu_van_ban.f1 | 1 |
| groups.D_metadata_nhieu_van_ban.exact_set | 1 |
| groups.D_metadata_nhieu_van_ban.n_documents | 2 |
| groups.D_metadata_nhieu_van_ban.case_ok | 14 |
| groups.D_metadata_nhieu_van_ban.avg_model_tool_calls | 2.14 |
| groups.D_metadata_nhieu_van_ban.avg_model_tool_rounds | 2.07 |
| groups.D_metadata_nhieu_van_ban.avg_tool_refusals | 0 |
| groups.D_metadata_nhieu_van_ban.metadata_ok | 14 |
| groups.D_metadata_nhieu_van_ban.metadata_ok_n | 14 |
| groups.E_nhieu_dieu.n | 14 |
| groups.E_nhieu_dieu.doc_ok | 12 |
| groups.E_nhieu_dieu.tool_ok | 14 |
| groups.E_nhieu_dieu.avg_ms | 6509 |
| groups.E_nhieu_dieu.precision | 0.9286 |
| groups.E_nhieu_dieu.recall | 0.9286 |
| groups.E_nhieu_dieu.f1 | 0.9286 |
| groups.E_nhieu_dieu.exact_set | 0.8571 |
| groups.E_nhieu_dieu.n_documents | 2 |
| groups.E_nhieu_dieu.case_ok | 11 |
| groups.E_nhieu_dieu.avg_model_tool_calls | 4.5 |
| groups.E_nhieu_dieu.avg_model_tool_rounds | 4.57 |
| groups.E_nhieu_dieu.avg_tool_refusals | 0 |
| groups.E_nhieu_dieu.chunk_ok | 11 |
| groups.E_nhieu_dieu.chunk_ok_n | 14 |
| groups.F_dieu_va_tu_khoa.n | 14 |
| groups.F_dieu_va_tu_khoa.doc_ok | 12 |
| groups.F_dieu_va_tu_khoa.tool_ok | 14 |
| groups.F_dieu_va_tu_khoa.avg_ms | 11969 |
| groups.F_dieu_va_tu_khoa.precision | 0.8929 |
| groups.F_dieu_va_tu_khoa.recall | 0.8929 |
| groups.F_dieu_va_tu_khoa.f1 | 0.8929 |
| groups.F_dieu_va_tu_khoa.exact_set | 0.8571 |
| groups.F_dieu_va_tu_khoa.n_documents | 1.929 |
| groups.F_dieu_va_tu_khoa.case_ok | 12 |
| groups.F_dieu_va_tu_khoa.avg_model_tool_calls | 5.21 |
| groups.F_dieu_va_tu_khoa.avg_model_tool_rounds | 5.43 |
| groups.F_dieu_va_tu_khoa.avg_tool_refusals | 0.07 |
| groups.F_dieu_va_tu_khoa.chunk_ok | 12 |
| groups.F_dieu_va_tu_khoa.chunk_ok_n | 14 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
