| Hệ thống | Accuracy (cả 240 câu) | Accuracy (câu có nêu) | Số câu có nêu | Nhóm thay đổi (42 câu) | Nhóm không thay đổi |
|---|---|---|---|---|---|
| bm25__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.679 (163/240) | 0.858 (163/190) | 190 | 0.262 (11/42) | 0.768 (152/198) |
| naive_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.704 (169/240) | 0.858 (169/197) | 197 | 0.143 (6/42) | 0.823 (163/198) |
| hybrid_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.721 (173/240) | 0.861 (173/201) | 201 | 0.143 (6/42) | 0.843 (167/198) |
| agentic_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.679 (163/240) | 0.872 (163/187) | 187 | 0.262 (11/42) | 0.768 (152/198) |
| agentic_rag_graph__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.604 (145/240) | 0.829 (145/175) | 175 | 0.190 (8/42) | 0.692 (137/198) |
| e2e__e2e_240__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1 | 0.929 (223/240) | 0.987 (223/226) | 226 | 0.857 (36/42) | 0.944 (187/198) |

- bm25__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 29; HET_HIEU_LUC_MOT_PHAN->None: 21; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 10; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 9; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 3; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 3
- naive_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->None: 26; CON_HIEU_LUC->None: 17; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 12; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 9; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 4; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 2
- hybrid_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): HET_HIEU_LUC_MOT_PHAN->None: 26; CON_HIEU_LUC->None: 13; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 12; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 8; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 3; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 3
- agentic_rag__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 31; HET_HIEU_LUC_MOT_PHAN->None: 22; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 11; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 8; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 2; HET_HIEU_LUC_MOT_PHAN->CON_HIEU_LUC: 2
- agentic_rag_graph__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 39; HET_HIEU_LUC_MOT_PHAN->None: 26; CON_HIEU_LUC->CHUA_CO_HIEU_LUC: 20; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 5; CON_HIEU_LUC->CHUA_CO_HIEU_LUC_MOT_PHAN: 2; CON_HIEU_LUC->HET_HIEU_LUC_TOAN_BO: 1
- e2e__e2e_240__nvidia_nvidia_nemotron-3.5-lightning-30b-a3b__run_1: sai theo (nhãn -> hệ thống nêu): CON_HIEU_LUC->None: 10; HET_HIEU_LUC_MOT_PHAN->None: 4; HET_HIEU_LUC_MOT_PHAN->KHONG_XAC_DINH: 2; CON_HIEU_LUC->HET_HIEU_LUC_MOT_PHAN: 1
