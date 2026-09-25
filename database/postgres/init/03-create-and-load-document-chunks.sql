\set ON_ERROR_STOP on

-- Load chunk metadata and content directly from the line-oriented JSON array.
-- Embeddings are stored separately in Qdrant.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS file_fdw;

CREATE TABLE IF NOT EXISTS document_chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    qdrant_id uuid NOT NULL UNIQUE,
    chunk_id text NOT NULL UNIQUE,
    doc_id text NOT NULL,
    chunk_type text,
    hierarchy_path jsonb NOT NULL DEFAULT '{}'::jsonb,
    content_text text NOT NULL
);

CREATE INDEX IF NOT EXISTS document_chunks_doc_id_idx
    ON document_chunks (doc_id);

DROP SERVER IF EXISTS document_chunk_files CASCADE;
CREATE SERVER document_chunk_files FOREIGN DATA WRAPPER file_fdw;

CREATE FOREIGN TABLE document_chunk_lines (raw_line text)
SERVER document_chunk_files
OPTIONS (
    filename '/data/processed/document_chunks.json',
    format 'csv',
    delimiter E'\x01',
    quote E'\x02',
    escape E'\x03'
);

BEGIN;

WITH source AS (
    SELECT trim(trailing ',' FROM btrim(raw_line))::jsonb AS value
    FROM document_chunk_lines
    WHERE btrim(raw_line) NOT IN ('[', ']')
      AND btrim(raw_line) <> ''
)
INSERT INTO document_chunks (
    qdrant_id,
    chunk_id,
    doc_id,
    chunk_type,
    hierarchy_path,
    content_text
)
SELECT
    uuid_generate_v5(
        '5b46dbca-5694-51d5-a9bc-6400b9144c27'::uuid,
        value->>'chunk_id'
    ),
    value->>'chunk_id',
    value->>'doc_id',
    value->>'chunk_type',
    COALESCE(value->'hierarchy_path', '{}'::jsonb),
    value->>'content_text'
FROM source
ON CONFLICT (chunk_id) DO UPDATE SET
    qdrant_id = EXCLUDED.qdrant_id,
    doc_id = EXCLUDED.doc_id,
    chunk_type = EXCLUDED.chunk_type,
    hierarchy_path = EXCLUDED.hierarchy_path,
    content_text = EXCLUDED.content_text;

COMMIT;

ANALYZE document_chunks;
DROP SERVER document_chunk_files CASCADE;

SELECT
    count(*) AS chunk_count,
    pg_size_pretty(pg_total_relation_size('document_chunks')) AS chunks_size
FROM document_chunks;
