CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    title text,
    so_ky_hieu text,
    ngay_ban_hanh date,
    loai_van_ban text,
    ngay_co_hieu_luc date,
    ngay_het_hieu_luc date,
    nganh text,
    linh_vuc text,
    co_quan_ban_hanh text,
    chuc_danh text,
    nguoi_ky text,
    pham_vi text,
    tinh_trang_hieu_luc text,
    has_relationship boolean NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS documents_so_ky_hieu_idx ON documents (so_ky_hieu);
CREATE INDEX IF NOT EXISTS documents_has_relationship_idx ON documents (id) WHERE has_relationship;

CREATE TABLE IF NOT EXISTS document_chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    qdrant_id uuid NOT NULL UNIQUE,
    chunk_id text NOT NULL UNIQUE,
    doc_id text NOT NULL,
    chunk_type text,
    hierarchy_path jsonb NOT NULL DEFAULT '{}'::jsonb,
    content_text text NOT NULL
);
CREATE INDEX IF NOT EXISTS document_chunks_doc_id_idx ON document_chunks (doc_id);

CREATE TABLE IF NOT EXISTS query_runs (
    run_id uuid PRIMARY KEY,
    query text NOT NULL,
    as_of_date date NOT NULL,
    date_source text NOT NULL,
    status text NOT NULL,
    limits jsonb,
    answer jsonb,
    diagnostics jsonb NOT NULL DEFAULT '[]'::jsonb,
    corpus_snapshot text,
    created_at timestamptz NOT NULL,
    finished_at timestamptz,
    duration_ms integer
);
CREATE INDEX IF NOT EXISTS query_runs_created_idx ON query_runs (created_at DESC, run_id);

CREATE TABLE IF NOT EXISTS trace_events (
    run_id uuid NOT NULL,
    seq integer NOT NULL,
    event jsonb NOT NULL,
    PRIMARY KEY (run_id, seq)
);

ALTER TABLE query_runs ADD COLUMN IF NOT EXISTS confidence text;
ALTER TABLE query_runs DROP COLUMN IF EXISTS clarification_options;

CREATE TABLE IF NOT EXISTS tool_payloads (
    run_id uuid NOT NULL,
    call_id text NOT NULL,
    payload jsonb NOT NULL,
    PRIMARY KEY (run_id, call_id)
);
