"""Hai test title_search hong: do xem ai sai, code hay test.

Chay::

    python experiments/title_fold/probe.py

(1) fold() Python vs vnlegal_fold() SQL tren CA 11.337 tieu de, khong phai
    120 mau. In ra dung nhung KY TU nao hai ben xu ly khac nhau.
(2) Nguong word_similarity: dem so van ban dat nguong voi "quy dinh" o 0.3 /
    0.55 / 0.9, de biet 200 ket qua la clamp hong hay la test gia dinh sai.
"""

from __future__ import annotations

import asyncio
import os
import sys
import unicodedata

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
)


def char_report(name: str, value: str) -> str:
    return "%s U+%04X %s" % (name, ord(value), unicodedata.name(value, "?"))


async def main() -> int:
    from vnlegalagent.infrastructure.postgres.connection import (
        PostgresSettings,
        create_connection_pool,
    )
    from vnlegalagent.infrastructure.postgres.title_search import (
        clamp_similarity,
        fold,
    )

    pool = await create_connection_pool(PostgresSettings.from_env())
    try:
        async with pool.acquire() as conn:
            exists = await conn.fetchval(
                "SELECT to_regprocedure('vnlegal_fold(text)') IS NOT NULL"
            )
            if not exists:
                print("vnlegal_fold() chua co; chay migration 001 truoc.")
                return 2

            rows = await conn.fetch(
                "SELECT id, title, vnlegal_fold(title) AS sql_folded "
                "FROM documents WHERE title IS NOT NULL"
            )
            print("tieu de kiem tra      : %d" % len(rows))

            mismatches = [r for r in rows if r["sql_folded"] != fold(r["title"])]
            print("tieu de lech Python/SQL: %d (%.2f%%)"
                  % (len(mismatches), 100.0 * len(mismatches) / max(len(rows), 1)))

            # Ky tu nao gay lech: hoi SQL tung ky tu mot, so voi fold() Python.
            chars = sorted({ch for r in mismatches for ch in r["title"]})
            folded = await conn.fetch(
                "SELECT ch, vnlegal_fold(ch) AS f FROM unnest($1::text[]) AS ch",
                chars,
            )
            offenders = [
                (r["ch"], r["f"], fold(r["ch"]))
                for r in folded
                if r["f"] != fold(r["ch"])
            ]
            print()
            print("ky tu hai ben xu ly khac nhau: %d" % len(offenders))
            for ch, sql_out, py_out in offenders:
                print("  %s  SQL=%r  Python=%r"
                      % (char_report("", ch).strip(), sql_out, py_out))

            print()
            print("vi du lech (toi da 3):")
            for r in mismatches[:3]:
                py = fold(r["title"])
                sq = r["sql_folded"]
                n = min(len(py), len(sq))
                i = next((k for k in range(n) if py[k] != sq[k]), n)
                print("  id=%s" % r["id"])
                print("    Python[%d:]: %r" % (i, py[i : i + 40]))
                print("    SQL   [%d:]: %r" % (i, sq[i : i + 40]))

            # (2) nguong
            print()
            print("clamp_similarity(0.0) = %r" % clamp_similarity(0.0))
            for thr in (0.3, 0.55, 0.9):
                n = await conn.fetchval(
                    "SELECT count(*) FROM documents WHERE title IS NOT NULL "
                    "AND word_similarity(vnlegal_fold($1), vnlegal_fold(title)) >= $2",
                    "quy dinh",
                    thr,
                )
                print("  'quy dinh' >= %.2f : %d van ban" % (thr, n))
            n_all = await conn.fetchval(
                "SELECT count(*) FROM documents WHERE title IS NOT NULL"
            )
            print("  tong cong          : %d van ban" % n_all)

            # Tim mot truy van ma nguong 0 va nguong 0.3 cho ket qua KHAC
            # nhau: do moi la bang chung cua clamp, con "quy dinh" bao hoa
            # word_similarity = 1.0 nen nguong nao cung tra ve day trang.
            print()
            print("truy van nao phan biet duoc nguong 0 va 0.3:")
            for q in (
                "thong tu bo tai chinh",
                "nghi dinh ve dau thau qua mang",
                "quyet dinh cong bo thu tuc hanh chinh",
                "xu phat vi pham hanh chinh giao thong",
                "danh muc thuoc bao hiem y te",
            ):
                counts = []
                for thr in (0.0, 0.3, 0.55):
                    counts.append(
                        await conn.fetchval(
                            "SELECT count(*) FROM documents WHERE title IS NOT NULL "
                            "AND word_similarity(vnlegal_fold($1), vnlegal_fold(title))"
                            " >= $2",
                            q,
                            thr,
                        )
                    )
                print("  %-40s 0.0=%-6d 0.3=%-6d 0.55=%d"
                      % (q, counts[0], counts[1], counts[2]))
    finally:
        await pool.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
