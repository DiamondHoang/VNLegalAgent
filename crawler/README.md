# VBPL Legal Document Crawler

Collects documents directly from VBPL. Dataset structure and field definitions were inspired by [Vietnamese Legal Documents by Thịnh Ngô (th1nhng0)](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents), licensed under CC BY 4.0.

## Run

From the `vn-legal-agent` project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\crawler\vbpl_crawler.py
```

Defaults: central-government catalog, 100 documents per page, issue dates on or after **2025-06-13**, and output in `data/raw/`. Previously stored document IDs are always refreshed, including documents issued before the cutoff.

| Option | Purpose |
|---|---|
| `--cutoff YYYY-MM-DD` | Change the issue-date cutoff. |
| `--output-dir PATH` | Change the output directory. |
| `--page-size N` | Set catalog page size. |
| `--max-pages N` | Limit catalog pages; `0` means all pages. Existing-ID refreshes are not limited. |
| `--restart` | Clear checkpoint and request queue; keep existing Parquet data. |
| `--catalog-action-id ID` | Override the Next.js Server Action ID if VBPL changes it. |

## Dataset

Three Parquet tables store document metadata, HTML content, and relationships. All columns contain strings; `null` means missing source data. Dates are normally `DD/MM/YYYY`; unrecognized dates retain their original text. Field names and source labels remain Vietnamese.

The crawler does not clean or chunk content, or download PDF/DOC attachments. Examples below are fictional.

### metadata.parquet

One row per document.

| Field | Meaning | Example |
|---|---|---|
| `id` | VBPL identifier used to join tables; distinct from the official document number. | `VB001` |
| `title` | Full document title. | Decision on local administrative activities |
| `so_ky_hieu` | Official document number and symbol. | `01/2025/QĐ-UBND` |
| `ngay_ban_hanh` | Issue date, which may differ from the effective date. | `10/06/2025` |
| `loai_van_ban` | Document type, such as law, decree, circular, or decision. | `Quyết định` |
| `ngay_co_hieu_luc` | Effective date reported by VBPL. | `20/06/2025` |
| `ngay_het_hieu_luc` | Expiration date. Missing data does not establish that a document remains effective. | `01/01/2026` or `null` |
| `ngay_dang_cong_bao` | Publication date in the official gazette. | `15/06/2025` |
| `nganh` | Sector classification used by VBPL. | `Giáo dục` |
| `linh_vuc` | Subject area. | `Giáo dục và đào tạo` |
| `co_quan_ban_hanh` | Issuing authority. | `Ủy ban nhân dân tỉnh A` |
| `chuc_danh` | Signer's position. | `Chủ tịch` |
| `nguoi_ky` | Signer's full name. | `Nguyễn Văn A` (fictional) |
| `pham_vi` | Central or local classification, rather than a complete description of applicability. | `Địa phương` |
| `tinh_trang_hieu_luc` | Effectiveness status reported at crawl time. | `Còn hiệu lực` |

Multiple values, such as issuing authorities, are deduplicated and joined with commas.

### content.parquet

One row per document with nonempty HTML returned by the source.

| Field | Meaning | Example |
|---|---|---|
| `id` | Document identifier matching `metadata.parquet`. | `VB001` |
| `content_html` | Raw HTML, potentially including tables and images. | `<p>Điều 1. ...</p>` |

A metadata row may have no corresponding content row. Nonempty HTML does not guarantee readable text; content may consist entirely of images.

### relationships.parquet

One row per directed relationship between two documents.

| Field | Meaning | Example |
|---|---|---|
| `doc_id` | Source document A. | `VB002` |
| `other_doc_id` | Related document B, which may be outside the dataset. | `VB001` |
| `relationship` | VBPL relationship label describing how A relates to B. | `Thay thế` (replaces) |

For example, `VB002 → VB001` with `relationship = Thay thế` means **VB002 replaces VB001**. Direction matters. Join either ID with metadata to find the document details, and join content by `id`.

Documents may have multiple relationships. Entries without a target ID are skipped; identical triples are deduplicated. Unknown relationship codes use the label `Loại quan hệ <code>`.

## Pipeline and Recovery

1. Read existing IDs and checkpoints; fetch the paginated central catalog through POST requests to the Next.js Server Action at `https://vbpl.vn/van-ban/trung-uong`.
2. Fetch eligible new IDs and all existing IDs from `https://vbpl-bientap-gateway.moj.gov.vn/api/qtdc/public/doc/{id}`. Recheck unknown issue dates in document details; skip failed responses.
3. Extract metadata, HTML, and relationships into a JSONL checkpoint under `data/crawl_state/` for the default output location.
4. After a normal spider finish, merge by ID, write the three Parquet tables, print statistics, and remove checkpoint state. Empty metadata values or HTML do not overwrite existing values. Successfully fetched documents receive their new relationship sets.

After interruption, rerun the same command to resume. A completed crawl can still miss documents whose requests failed. The crawler does not filter by document type, effectiveness status, empty titles, or image-only content.

## Code Layout

| File | Responsibility |
|---|---|
| `vbpl_crawler.py` | CLI, crawl orchestration, and checkpoint lifecycle. |
| `vbpl_spider.py` | Catalog and document requests. |
| `schema.py` | Output fields and API response conversion. |
| `parquet_store.py` | Merge updates and write Parquet tables. |
| `config.py` | Endpoints, concurrency, throttling, timeouts, and retries. |
