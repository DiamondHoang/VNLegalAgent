# ports

Giao diện (Protocol) cho kho văn bản, kho ngữ nghĩa, kho quan hệ, embedding, reranker, LLM và lịch sử lượt chạy.

**Ranh giới**: Chỉ phụ thuộc `contracts`. `retrieval`, `reasoning`, `orchestration` chỉ nói chuyện qua các port này, nên test bằng fake (`tests/fakes.py`).
