# Temporal Validity Engine Agent — kết quả test

- Thời điểm chạy: 2026-11-27T22:42:54 (0.1 giây)
- Model (theo .env): **không dùng LLM**
- Tập test: `dataset/agent-tests/temporal_validity_engine.jsonl` (200 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_temporal_validity_engine.py`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| all.n_docs | 311 |
| all.accuracy | 1 |
| macro_f1 | 1 |
| per_class.CON_HIEU_LUC.support | 169 |
| per_class.CON_HIEU_LUC.precision | 1 |
| per_class.CON_HIEU_LUC.recall | 1 |
| per_class.CON_HIEU_LUC.f1 | 1 |
| per_class.CHUA_CO_HIEU_LUC.support | 47 |
| per_class.CHUA_CO_HIEU_LUC.precision | 1 |
| per_class.CHUA_CO_HIEU_LUC.recall | 1 |
| per_class.CHUA_CO_HIEU_LUC.f1 | 1 |
| per_class.HET_HIEU_LUC_TOAN_BO.support | 33 |
| per_class.HET_HIEU_LUC_TOAN_BO.precision | 1 |
| per_class.HET_HIEU_LUC_TOAN_BO.recall | 1 |
| per_class.HET_HIEU_LUC_TOAN_BO.f1 | 1 |
| per_class.HET_HIEU_LUC_MOT_PHAN.support | 46 |
| per_class.HET_HIEU_LUC_MOT_PHAN.precision | 1 |
| per_class.HET_HIEU_LUC_MOT_PHAN.recall | 1 |
| per_class.HET_HIEU_LUC_MOT_PHAN.f1 | 1 |
| per_class.TAM_NGUNG_HIEU_LUC.support | 6 |
| per_class.TAM_NGUNG_HIEU_LUC.precision | 1 |
| per_class.TAM_NGUNG_HIEU_LUC.recall | 1 |
| per_class.TAM_NGUNG_HIEU_LUC.f1 | 1 |
| per_class.KHONG_XAC_DINH.support | 10 |
| per_class.KHONG_XAC_DINH.precision | 1 |
| per_class.KHONG_XAC_DINH.recall | 1 |
| per_class.KHONG_XAC_DINH.f1 | 1 |
| by_kind.amender_missing_date.n_docs | 6 |
| by_kind.amender_missing_date.accuracy | 1 |
| by_kind.ancestor_repeal.n_docs | 12 |
| by_kind.ancestor_repeal.accuracy | 1 |
| by_kind.chain_context.n_docs | 16 |
| by_kind.chain_context.accuracy | 1 |
| by_kind.chain_derive.n_docs | 12 |
| by_kind.chain_derive.accuracy | 1 |
| by_kind.correction_only.n_docs | 6 |
| by_kind.correction_only.accuracy | 1 |
| by_kind.date_boundary.n_docs | 51 |
| by_kind.date_boundary.accuracy | 1 |
| by_kind.informational_trap.n_docs | 6 |
| by_kind.informational_trap.accuracy | 1 |
| by_kind.middle_repealed.n_docs | 12 |
| by_kind.middle_repealed.accuracy | 1 |
| by_kind.missing_start.n_docs | 10 |
| by_kind.missing_start.accuracy | 1 |
| by_kind.no_new_text.n_docs | 4 |
| by_kind.no_new_text.accuracy | 1 |
| by_kind.no_transitive.n_docs | 12 |
| by_kind.no_transitive.accuracy | 1 |
| by_kind.old_text_mismatch.n_docs | 6 |
| by_kind.old_text_mismatch.accuracy | 1 |
| by_kind.partial_then_replaced.n_docs | 9 |
| by_kind.partial_then_replaced.accuracy | 1 |
| by_kind.provision_change.n_docs | 28 |
| by_kind.provision_change.accuracy | 1 |
| by_kind.same_day_conflict.n_docs | 12 |
| by_kind.same_day_conflict.accuracy | 1 |
| by_kind.sequential_amend.n_docs | 9 |
| by_kind.sequential_amend.accuracy | 1 |
| by_kind.snapshot_vs_date.n_docs | 20 |
| by_kind.snapshot_vs_date.accuracy | 1 |
| by_kind.status_only.n_docs | 60 |
| by_kind.status_only.accuracy | 1 |
| by_kind.suspend_scope.n_docs | 8 |
| by_kind.suspend_scope.accuracy | 1 |
| by_kind.whole_doc_amend.n_docs | 6 |
| by_kind.whole_doc_amend.accuracy | 1 |
| by_kind.whole_repeal.n_docs | 6 |
| by_kind.whole_repeal.accuracy | 1 |
| boundary_by_point.end-1.n_docs | 7 |
| boundary_by_point.end-1.accuracy | 1 |
| boundary_by_point.end.n_docs | 10 |
| boundary_by_point.end.accuracy | 1 |
| boundary_by_point.end+1.n_docs | 10 |
| boundary_by_point.end+1.accuracy | 1 |
| boundary_by_point.start-1.n_docs | 7 |
| boundary_by_point.start-1.accuracy | 1 |
| boundary_by_point.start.n_docs | 10 |
| boundary_by_point.start.accuracy | 1 |
| boundary_by_point.start+1.n_docs | 7 |
| boundary_by_point.start+1.accuracy | 1 |
| order_invariance | 1 |
| hierarchy.n | 53 |
| hierarchy.path_found | 1 |
| hierarchy.applied_set_exact | 1 |
| hierarchy.status_acc | 1 |
| hierarchy.status_acc_when_applied | 1 |
| hierarchy.effective_text_acc | 1 |
| hierarchy.conflict_flag_acc | 1 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
