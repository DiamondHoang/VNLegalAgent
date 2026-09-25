\set ON_ERROR_STOP on

BEGIN;

WITH metadata_json AS (
    SELECT pg_read_file('/data/export/metadata.json')::jsonb AS payload
),
relationships_json AS (
    SELECT pg_read_file('/data/export/relationships.json')::jsonb AS payload
),
affected_documents AS (
    SELECT DISTINCT relationship.other_doc_id
    FROM relationships_json
    CROSS JOIN LATERAL jsonb_to_recordset(relationships_json.payload) AS relationship (
        doc_id text,
        other_doc_id text,
        relationship text
    )
    WHERE relationship.relationship IN (
        'Bãi bỏ',
        'Bản dịch',
        'Căn cứ',
        'Dẫn chiếu',
        'Đình chỉ thi hành',
        'Đính chính',
        'Hợp nhất',
        'Hướng dẫn áp dụng',
        'Quy định chi tiết, hướng dẫn thi hành',
        'Sửa đổi, bổ sung',
        'Tạm ngưng hiệu lực',
        'Thay thế',
        'Bổ sung',
        'Giải thích',
        'Công bố'
    )
)
INSERT INTO documents (
    id, title, so_ky_hieu, ngay_ban_hanh, loai_van_ban,
    ngay_co_hieu_luc, ngay_het_hieu_luc, nganh, linh_vuc,
    co_quan_ban_hanh, chuc_danh, nguoi_ky, pham_vi,
    tinh_trang_hieu_luc, has_relationship
)
SELECT
    metadata.id,
    metadata.title,
    metadata.so_ky_hieu,
    metadata.ngay_ban_hanh,
    metadata.loai_van_ban,
    metadata.ngay_co_hieu_luc,
    metadata.ngay_het_hieu_luc,
    metadata.nganh,
    metadata.linh_vuc,
    metadata.co_quan_ban_hanh,
    metadata.chuc_danh,
    metadata.nguoi_ky,
    metadata.pham_vi,
    metadata.tinh_trang_hieu_luc,
    affected_documents.other_doc_id IS NOT NULL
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
LEFT JOIN affected_documents ON affected_documents.other_doc_id = metadata.id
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
    tinh_trang_hieu_luc = EXCLUDED.tinh_trang_hieu_luc,
    has_relationship = EXCLUDED.has_relationship;

COMMIT;
