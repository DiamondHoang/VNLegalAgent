# Agent tests

Query Planning prompt names are `zero_shot_description` (route descriptions),
`zero_shot_rules` (explicit routing rules), and `few_shot` (examples).
The same names are used in `.env`, code and saved result directories.

Evidence Analysis prompts include chunk hierarchy metadata. Source reconciliation
uses unique amendment directives and supplied target provisions to fill original
text and citations; it never reads test gold. `diagnose_legal_evidence.py` audits
silver labels and replays saved raw responses without API calls, writing separate
`source_diagnosis.json` and `.md` artifacts. Replay is not a fresh model benchmark.
Evidence text scoring normalizes punctuation whitespace and accepts leading
excerpts, not arbitrary shared substrings (which could hide negation errors).

Relationship evaluation reads configured Neo4j without writes or fixture loading.
`LEGAL_RELATIONSHIP_RETRIEVAL_MAX_DEPTH=5` sets runtime depth.
`LEGAL_RELATIONSHIP_RETRIEVAL_TEST_DEPTHS=[1,2,3,5]` selects evaluation depths.
All use full BFS without a document count cap, as does runtime relationship retrieval.
Only five metrics are reported: Edge precision, Edge recall, Edge F1, Exact match,
and latency P95. `algorithm_accuracy` compares each run with independent gold at
its requested depth. `coverage_at_reference_depth` compares every run with gold at
the largest configured test depth. Metrics are macro-averages across cases; latency
P95 uses nearest rank. Exact match includes node depths and edges. Only real cases with existing roots are scored;
excluded synthetic cases and missing roots are reported. Traversal still honors requested types and depth.
Keep the database stable while evaluating. Results and resume are isolated by DB
snapshot and evaluation version under `neo4j_live/<snapshot>/depth_<N>/`.

The relationship dataset contains 240 real cases, including 94 hard cases mined
read-only from verified live Neo4j edges (70 mixed-direction, 24 deep-reference cases).
Each new case includes its document number, graph features, snapshot provenance and
untruncated gold at depth 5. Existing real records are preserved. The generator
`replace_synthetic_relationship_cases.py` replaces only synthetic records and is a
no-op once none remain.
Historical relationship results use descriptive names: `fixture_path_traversal_case_limits`,
`fixture_full_bfs_case_limits`, `fixture_path_traversal_depth_3_max_50` for fixture runs;
`path_traversal_case_limits`, `bfs_traversal_case_limits`,
`path_traversal_depth_3_max_50` for earlier live runs. These remain historical
results with their original metrics and conditions, separate from current `depth_<N>` runs.

7 script, mỗi agent một script, đặt tên theo `figures/architecture.png`. Cấu hình (model, DB, lựa chọn prompt/chế độ, số câu chạy) lấy **hoàn toàn từ `.env`** (xem `.env.example`), script không nhận tham số dòng lệnh.

| # | Agent | Script | Tập test (`dataset/agent-tests/`) |
|---|---|---|---|
| 1 | Query Planning | `test_query_planning.py` | `query_planning.jsonl` (bản sao của `dataset/e2e/e2e_240.jsonl`) |
| 2 | Legal Document Retrieval | `test_legal_document_retrieval.py` | `legal_document_retrieval.json` |
| 3 | Hybrid Retrieval | `test_hybrid_retrieval.py` | `hybrid_retrieval.json` |
| 4 | Legal Relationship Retrieval | `test_legal_relationship_retrieval.py` | `legal_relationship_retrieval.jsonl` |
| 5 | Legal Evidence Analysis | `test_legal_evidence_analysis.py` | `legal_evidence_analysis.jsonl` |
| 6 | Temporal Validity Engine | `test_temporal_validity_engine.py` | `temporal_validity_engine.jsonl` |
| 7 | Grounded Answer | `test_grounded_answer.py` | `grounded_answer.jsonl` |

Chạy (cần Postgres/Qdrant/Neo4j đã nạp: `docker compose up`; test Hybrid Retrieval còn cần chỉ mục BM25 ở `BM25_INDEX_DIR`, xem README gốc mục "Dựng lại chỉ mục BM25"):

```
cd backend && ../.venv/Scripts/python.exe scripts/agents/test_<tên_agent>.py
```

Kết quả ghi vào `results/agent-tests/<agent>/<model>/run_N/` (riêng Query Planning, Document Retrieval, Hybrid Retrieval, Relationship Retrieval có so sánh biến thể: `<model>/<biến_thể>/run_N/`) (`trace.jsonl`, `result.json`, `report.md`, `run.log`, `.complete`). Cùng model: run mới nhất chưa đủ thì tự chạy tiếp, đủ rồi thì mở `run_{N+1}` (không cần env resume). `report.md` ghi tên model theo `.env`. Đặt `TEST_LIMIT=N` để chạy thử N câu đầu.
