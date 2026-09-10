"""Cấu hình và giới hạn truy cập cho VBPL 2026."""

CATALOG_URL = "https://vbpl.vn/van-ban/trung-uong"
DETAIL_URL = "https://vbpl-bientap-gateway.moj.gov.vn/api/qtdc/public/doc/{}"
DEFAULT_CATALOG_ACTION = "c529d164f28418e5898a834422629e64c6816af1"

SPIDER_SETTINGS = {
    # A modestly higher ceiling improves detail-fetch throughput while
    # AutoThrottle immediately backs off when either VBPL host slows down.
    "CONCURRENT_REQUESTS": 12,
    "CONCURRENT_REQUESTS_PER_DOMAIN": 6,
    "DOWNLOAD_DELAY": 0.25,
    "RANDOMIZE_DOWNLOAD_DELAY": True,
    "DOWNLOAD_TIMEOUT": 45,
    "RETRY_TIMES": 6,
    "RETRY_HTTP_CODES": [408, 429, 500, 502, 503, 504],
    "AUTOTHROTTLE_ENABLED": True,
    "AUTOTHROTTLE_START_DELAY": 0.25,
    "AUTOTHROTTLE_MAX_DELAY": 60.0,
    "AUTOTHROTTLE_TARGET_CONCURRENCY": 3.0,
    "USER_AGENT": "VNLegalAgent VBPL research crawler (respectful incremental refresh)",
}
