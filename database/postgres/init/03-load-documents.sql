\set ON_ERROR_STOP on

BEGIN;

WITH metadata_json AS (
    SELECT pg_read_file('/data/export/metadata.json')::jsonb AS payload
)
INSERT INTO documents (
    id, title, so_ky_hieu, ngay_ban_hanh, loai_van_ban,
    ngay_co_hieu_luc, ngay_het_hieu_luc, nganh, linh_vuc,
    co_quan_ban_hanh, chuc_danh, nguoi_ky, pham_vi,
    tinh_trang_hieu_luc
)
SELECT metadata.*
FROM metadata_json
CROSS JOIN LATERAL jsonb_to_recordset(metadata_json.payload) AS metadata (
    id text,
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
    tinh_trang_hieu_luc text
)
ON CONFLICT (id) DO UPDATE SET
    title = EXCLUDED.title,
    so_ky_hieu = EXCLUDED.so_ky_hieu,
    ngay_ban_hanh = EXCLUDED.ngay_ban_hanh,
    loai_van_ban = EXCLUDED.loai_van_ban,
    ngay_co_hieu_luc = EXCLUDED.ngay_co_hieu_luc,
    ngay_het_hieu_luc = EXCLUDED.ngay_het_hieu_luc,
    nganh = EXCLUDED.nganh,
    linh_vuc = EXCLUDED.linh_vuc,
    co_quan_ban_hanh = EXCLUDED.co_quan_ban_hanh,
    chuc_danh = EXCLUDED.chuc_danh,
    nguoi_ky = EXCLUDED.nguoi_ky,
    pham_vi = EXCLUDED.pham_vi,
    tinh_trang_hieu_luc = EXCLUDED.tinh_trang_hieu_luc;

COMMIT;
