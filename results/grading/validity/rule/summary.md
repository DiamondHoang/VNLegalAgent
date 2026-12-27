# Validity Accuracy (rule)

| Hệ thống | Accuracy (toàn bộ) | Accuracy (câu có nêu) | Số câu có nêu | Nhóm thay đổi | Nhóm không thay đổi |
|---|---|---|---|---|---|
| bm25__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.625 (150/240) | 0.732 (150/205) | 205 | 0.258 (31/120) | 0.992 (119/120) |
| naive_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.588 (141/240) | 0.770 (141/183) | 183 | 0.208 (25/120) | 0.967 (116/120) |
| hybrid_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.617 (148/240) | 0.736 (148/201) | 201 | 0.242 (29/120) | 0.992 (119/120) |
| agentic_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.604 (145/240) | 0.718 (145/202) | 202 | 0.275 (33/120) | 0.933 (112/120) |
| agentic_rag_graph__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.683 (164/240) | 0.927 (164/177) | 177 | 0.500 (60/120) | 0.867 (104/120) |
| e2e__e2e_240__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.933 (224/240) | 0.996 (224/225) | 225 | 0.933 (112/120) | 0.933 (112/120) |

- bm25__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 55; HET_HIEU_LUC_MOT_PHAN->None: 21; CON_HIEU_LUC->None: 12; HET_HIEU_LUC_TOAN_BO->None: 2
- naive_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 42; HET_HIEU_LUC_MOT_PHAN->None: 34; CON_HIEU_LUC->None: 21; HET_HIEU_LUC_TOAN_BO->None: 2
- hybrid_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 53; HET_HIEU_LUC_MOT_PHAN->None: 23; CON_HIEU_LUC->None: 14; HET_HIEU_LUC_TOAN_BO->None: 2
- agentic_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 57; HET_HIEU_LUC_MOT_PHAN->None: 19; CON_HIEU_LUC->None: 18; HET_HIEU_LUC_TOAN_BO->None: 1
- agentic_rag_graph__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->None: 32; CON_HIEU_LUC->None: 28; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 13; HET_HIEU_LUC_TOAN_BO->None: 3
- e2e__e2e_240__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 9; HET_HIEU_LUC_MOT_PHAN->None: 5; HET_HIEU_LUC_MOT_PHAN->HET_HIEU_LUC_TOAN_BO: 1; HET_HIEU_LUC_TOAN_BO->None: 1
