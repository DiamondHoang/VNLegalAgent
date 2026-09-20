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
