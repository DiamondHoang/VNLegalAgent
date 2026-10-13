-- Title search support for the document lane (member A).
--
-- Run against a database that already holds the 2026-09-24 import. Additive
-- and idempotent: creates two bundled contrib extensions, one helper function
-- and one index. It touches no data and no existing object, so it does NOT
-- require reloading the 672.614 chunks.
--
--     docker compose exec -T postgres psql -U dev -d vnlegal \
--         -f - < src/vnlegalagent/infrastructure/postgres/migrations/001_title_search.sql
--
-- Người dùng và tên cơ sở dữ liệu lấy từ POSTGRES_USER / POSTGRES_DB trong
-- .env (hiện là dev / vnlegal). Bản nháp của file này ghi nhầm là
-- postgres / vnlegalagent, chạy sẽ báo không tìm thấy cơ sở dữ liệu.
--
-- Deliberately NOT added to database/postgres/init/: those scripts also load
-- the data, so a teammate picking this up would have to rebuild everything.
-- Propose it to the integration owner separately.

BEGIN;

CREATE EXTENSION IF NOT EXISTS unaccent;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Why a wrapper instead of calling unaccent() directly in the index:
-- the one-argument unaccent() is STABLE, not IMMUTABLE, because it resolves
-- its dictionary at run time. PostgreSQL refuses a STABLE function in an
-- index expression. The two-argument form takes the dictionary explicitly and
-- can therefore be declared IMMUTABLE.
--
-- Folding is lower() + diacritic removal, so "Thông tư" and "thong tu" land
-- on the same string. Vietnamese legal titles are written with full
-- diacritics; people searching for them often are not.
CREATE OR REPLACE FUNCTION vnlegal_fold(input text)
RETURNS text
LANGUAGE sql
IMMUTABLE
STRICT
PARALLEL SAFE
AS $$
    SELECT lower(public.unaccent('public.unaccent'::regdictionary, input))
$$;

COMMENT ON FUNCTION vnlegal_fold(text) IS
    'Lowercase + strip diacritics. IMMUTABLE so it can back an index. '
    'Mirrored in Python by infrastructure/postgres/title_search.py:fold().';

-- gin_trgm_ops serves both access paths used by the document lane:
--   * LIKE '%...%' on the folded title (diacritic-insensitive substring)
--   * the <% operator behind word_similarity (typo tolerance)
-- documents holds 11.337 rows, so this builds in seconds.
CREATE INDEX IF NOT EXISTS documents_title_fold_trgm_idx
    ON documents USING gin (vnlegal_fold(title) gin_trgm_ops);

COMMIT;

-- Verification:
--   SELECT vnlegal_fold('Thông tư số 88/2025/TT-BTC');
--     -> thong tu so 88/2025/tt-btc
--   SELECT title FROM documents
--    WHERE vnlegal_fold(title) LIKE '%' || vnlegal_fold('thong tu bo tai chinh') || '%'
--    LIMIT 5;
