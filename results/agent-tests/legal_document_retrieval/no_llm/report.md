# Legal Document Retrieval Agent — so sánh các biến thể

- Model (theo .env): **không dùng LLM**
- Biến thể đã chạy: [deterministic](deterministic/run_1/report.md), [ladder](ladder/run_1/report.md), [agent](../nvidia_nvidia_nemotron-3.5-lightning-30b-a3b/agent/run_1/report.md)
- Biến thể dùng cho e2e do .env quyết định, không phải do lần test này.

| chỉ số | deterministic | ladder | agent |
|---|---|---|---|
| mode | deterministic | ladder | agent |
| all.n | 84 | 21 | 84 |
| all.doc_ok | 7 | 21 | 76 |
| all.tool_ok | 42 | 21 | 84 |
| all.avg_ms | 34 | 105 | 6568 |
| all.precision | 0.0833 | 0.9444 | 0.911 |
| all.recall | 0.0833 | 1 | 0.926 |
| all.f1 | 0.0833 | 0.9603 | 0.9097 |
| all.exact_set | 0.0833 | 0.9048 | 0.869 |
| all.n_documents | 0.0833 | 1.143 | 3.548 |
| all.case_ok | 0 | 19 | 69 |
| all.avg_tool_refusals | 0 | 0 | 0.06 |
| all.rung_ok | 0 | 21 | 18 |
| all.rung_ok_n | 21 | 21 | 21 |
| all.filters_ok | 0 |  | 7 |
| all.filters_ok_n | 14 |  | 14 |
| all.metadata_ok | 0 |  | 14 |
| all.metadata_ok_n | 14 |  | 14 |
| all.chunk_ok | 0 |  | 23 |
| all.chunk_ok_n | 28 |  | 28 |
| groups.A_tra_tai_lieu.n | 14 | 7 | 14 |
| groups.A_tra_tai_lieu.doc_ok | 7 | 7 | 14 |
| groups.A_tra_tai_lieu.tool_ok | 14 | 7 | 14 |
| groups.A_tra_tai_lieu.avg_ms | 34 | 35 | 2122 |
| groups.A_tra_tai_lieu.precision | 0.5 | 1 | 1 |
| groups.A_tra_tai_lieu.recall | 0.5 | 1 | 1 |
| groups.A_tra_tai_lieu.f1 | 0.5 | 1 | 1 |
| groups.A_tra_tai_lieu.exact_set | 0.5 | 1 | 1 |
| groups.A_tra_tai_lieu.n_documents | 0.5 | 1 | 1 |
| groups.A_tra_tai_lieu.case_ok | 0 | 7 | 14 |
| groups.A_tra_tai_lieu.avg_tool_refusals | 0 | 0 | 0 |
| groups.A_tra_tai_lieu.rung_ok | 0 | 7 | 7 |
| groups.A_tra_tai_lieu.rung_ok_n | 7 | 7 | 7 |
| groups.B_tieu_de_mo_rong.n | 14 | 14 | 14 |
| groups.B_tieu_de_mo_rong.doc_ok | 0 | 14 | 14 |
| groups.B_tieu_de_mo_rong.tool_ok | 14 | 14 | 14 |
| groups.B_tieu_de_mo_rong.avg_ms | 31 | 140 | 5252 |
| groups.B_tieu_de_mo_rong.precision | 0 | 0.9167 | 0.9643 |
| groups.B_tieu_de_mo_rong.recall | 0 | 1 | 1 |
| groups.B_tieu_de_mo_rong.f1 | 0 | 0.9405 | 0.9762 |
| groups.B_tieu_de_mo_rong.exact_set | 0 | 0.8571 | 0.9286 |
| groups.B_tieu_de_mo_rong.n_documents | 0 | 1.214 | 1.071 |
| groups.B_tieu_de_mo_rong.case_ok | 0 | 12 | 11 |
| groups.B_tieu_de_mo_rong.avg_tool_refusals | 0 | 0 | 0.14 |
| groups.B_tieu_de_mo_rong.rung_ok | 0 | 14 | 11 |
| groups.B_tieu_de_mo_rong.rung_ok_n | 14 | 14 | 14 |
| groups.C_loc_metadata.n | 14 |  | 14 |
| groups.C_loc_metadata.doc_ok | 0 |  | 10 |
| groups.C_loc_metadata.tool_ok | 14 |  | 14 |
| groups.C_loc_metadata.avg_ms | 34 |  | 7484 |
| groups.C_loc_metadata.precision | 0 |  | 0.68 |
| groups.C_loc_metadata.recall | 0 |  | 0.7347 |
| groups.C_loc_metadata.f1 | 0 |  | 0.6605 |
| groups.C_loc_metadata.exact_set | 0 |  | 0.5714 |
| groups.C_loc_metadata.n_documents | 0 |  | 13.29 |
| groups.C_loc_metadata.case_ok | 0 |  | 7 |
| groups.C_loc_metadata.avg_tool_refusals | 0 |  | 0.14 |
| groups.C_loc_metadata.filters_ok | 0 |  | 7 |
| groups.C_loc_metadata.filters_ok_n | 14 |  | 14 |
| groups.D_metadata_nhieu_van_ban.n | 14 |  | 14 |
