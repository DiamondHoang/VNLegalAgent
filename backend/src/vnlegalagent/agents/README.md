# agents

7 agent đặt tên đúng theo `figures/architecture.png`; mỗi agent là một gói, tên gói = tên agent.

| # | Gói | Vai trò | LLM |
|---|---|---|---|
| 1 | `query_planning` | chọn điểm vào: LEGAL_DOCUMENT_RETRIEVAL hay HYBRID_RETRIEVAL | có |
| 2 | `legal_document_retrieval` | lấy văn bản + metadata (số hiệu/tiêu đề), tìm trong một văn bản | có (tool agent) |
| 3 | `hybrid_retrieval` | dense + BM25 → RRF → rerank | không |
| 4 | `legal_relationship_retrieval` | truy vết sửa đổi/bãi bỏ và các điều khoản liên quan trên Neo4j | không |
| 5 | `legal_evidence_analysis` | hợp nhất bằng chứng (`fusion.py`) + trích xuất thay đổi (`analyze.py`, LLM) | một phần |
| 6 | `temporal_validity_engine` | áp luật theo ngày cho từng điều khoản (hàm thuần) | không |
| 7 | `grounded_answer` | kiểm chứng claim + trích dẫn, nêu ngày và độ không chắc chắn | có |

**Ranh giới**: chỉ phụ thuộc `contracts`, `ports`, `config` (kiểm tra bởi `tests/unit/test_architecture.py`). Việc bọc thành tool LangChain nằm ở `orchestration/agent_tools.py`. Hiệu lực là hàm thuần; LLM không quyết định hiệu lực, mọi trích dẫn phải trỏ tới đoạn có thật.

Tên trace (`contracts/trace.py: AgentId`), khóa `options.yaml`, tập test (`dataset/agent-tests/<agent>.*`) và script (`backend/scripts/agents/test_<agent>.py`) dùng cùng tên này.
