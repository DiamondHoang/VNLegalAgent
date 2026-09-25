\set ON_ERROR_STOP on

DO $$
DECLARE
    required_path text;
BEGIN
    FOREACH required_path IN ARRAY ARRAY[
        '/data/export/metadata.json',
        '/data/export/relationships.json',
        '/data/processed/document_chunks.json'
    ] LOOP
        IF pg_stat_file(required_path, true) IS NULL THEN
            RAISE EXCEPTION 'Missing required data file: %. Place the data directory before starting Docker Compose.', required_path;
        END IF;
    END LOOP;
END $$;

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

-- Keep the script safe to rerun against databases created before this column
-- was introduced.
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS has_relationship boolean NOT NULL DEFAULT false;

CREATE INDEX IF NOT EXISTS documents_has_relationship_idx
    ON documents (id)
    WHERE has_relationship;
