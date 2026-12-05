| Hệ thống | Accuracy (cả 240 câu) | Accuracy (câu có nêu) | Số câu có nêu | Nhóm thay đổi (42 câu) | Nhóm không thay đổi |
|---|---|---|---|---|---|
| bm25__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.812 (195/240) | 0.886 (195/220) | 220 | 0.357 (15/42) | 0.909 (180/198) |
| naive_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.758 (182/240) | 0.905 (182/201) | 201 | 0.214 (9/42) | 0.874 (173/198) |
| hybrid_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.792 (190/240) | 0.876 (190/217) | 217 | 0.262 (11/42) | 0.904 (179/198) |
| agentic_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.717 (172/240) | 0.887 (172/194) | 194 | 0.262 (11/42) | 0.813 (161/198) |
| agentic_rag_graph__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.654 (157/240) | 0.826 (157/190) | 190 | 0.262 (11/42) | 0.737 (146/198) |
| e2e__e2e_240__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.958 (230/240) | 0.996 (230/231) | 231 | 0.976 (41/42) | 0.955 (189/198) |

- bm25__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->None: 15; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 12; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 6; CON_HIEU_LUC->None: 5; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 3; HET_HIEU_LUC_MOT_PHAN->HET_HIEU_LUC_TOAN_BO: 2
- naive_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->None: 23; CON_HIEU_LUC->None: 16; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 8; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 4; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 3; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 3
- hybrid_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->None: 19; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 12; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 7; CON_HIEU_LUC->None: 4; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 3; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 2
- agentic_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 24; HET_HIEU_LUC_MOT_PHAN->None: 22; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 11; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 6; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 2; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 2
- agentic_rag_graph__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 29; HET_HIEU_LUC_MOT_PHAN->None: 21; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 14; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 9; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 4; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 4
- e2e__e2e_240__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 8; HET_HIEU_LUC_MOT_PHAN->None: 1; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 1
