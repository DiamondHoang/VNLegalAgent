"""Scrapy spider for the Next.js catalog and document details from the VBPL API."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import scrapy

from config import CATALOG_URL, DEFAULT_CATALOG_ACTION, DETAIL_URL, SPIDER_SETTINGS
from schema import date_from_portal, document_item, unwrap_catalog


class Vbpl2026Spider(scrapy.Spider):
    name = "vbpl_2026"
    custom_settings = SPIDER_SETTINGS

    def __init__(self, cutoff: str, existing_ids: str = "", page_size: int = 100,
                 max_pages: int = 0, catalog_action_id: str = DEFAULT_CATALOG_ACTION,
                 checkpoint_file: str = "", **kwargs: Any):
        super().__init__(**kwargs)
        self.cutoff = date.fromisoformat(cutoff)
        self.existing_ids = set(filter(None, existing_ids.split(",")))
        self.completed_ids = self._checkpoint_ids(checkpoint_file)
        self.seen_ids: set[str] = set(self.completed_ids)
        self.page_size, self.max_pages, self.catalog_action_id = int(page_size), int(max_pages), catalog_action_id

    @staticmethod
    def _checkpoint_ids(checkpoint_file: str) -> set[str]:
        path = Path(checkpoint_file) if checkpoint_file else None
        if not path or not path.exists():
            return set()
        completed: set[str] = set()
        with path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    completed.add(str(json.loads(line)["metadata"]["id"]))
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
        return completed

    async def start(self):
        yield self._catalog_request(1)

    def _catalog_request(self, page_number: int) -> scrapy.Request:
        body = json.dumps([{"pageNumber": page_number, "pageSize": self.page_size}], separators=(",", ":"))
        return scrapy.Request(CATALOG_URL, method="POST", body=body, callback=self.parse_catalog,
            cb_kwargs={"page_number": page_number}, headers={"Accept": "text/x-component",
            "Content-Type": "text/plain;charset=UTF-8", "Next-Action": self.catalog_action_id,
            "Origin": "https://vbpl.vn", "Referer": CATALOG_URL})

    def parse_catalog(self, response: scrapy.http.Response, page_number: int):
        catalog = unwrap_catalog(response.text)
        if not catalog:
            raise scrapy.exceptions.CloseSpider("Không đọc được catalog; hãy truyền --catalog-action-id mới.")
        if page_number == 1:
            pages = math.ceil(int(catalog.get("total") or 0) / self.page_size)
            if self.max_pages:
                pages = min(pages, self.max_pages)
            for number in range(2, pages + 1):
                yield self._catalog_request(number)
        for item in catalog["items"]:
            doc_id = str(item.get("id") or "")
            issued = date_from_portal(item.get("issueDate"))
            # Recheck unrecognized catalog dates through the detail API to avoid
            # missing documents when the portal changes its date format.
            if doc_id and (issued is None or issued >= self.cutoff):
                request = self._detail_request(doc_id)
                if request:
                    yield request
        if page_number == 1:
            for doc_id in self.existing_ids:
                request = self._detail_request(doc_id)
                if request:
                    yield request

    def _detail_request(self, doc_id: str) -> scrapy.Request | None:
        if doc_id in self.seen_ids:
            return None
        self.seen_ids.add(doc_id)
        return scrapy.Request(DETAIL_URL.format(doc_id), callback=self.parse_document,
            headers={"Accept": "application/json", "Referer": "https://vbpl.vn/"},
            meta={"handle_httpstatus_all": True, "doc_id": doc_id})

    def parse_document(self, response: scrapy.http.Response):
        if str(response.meta["doc_id"]) in self.completed_ids:
            return
        if response.status >= 400:
            self.logger.warning("Detail %s returned HTTP %s", response.meta["doc_id"], response.status)
            return
        try:
            payload = response.json()
            document = payload.get("data") if payload.get("success") is True else None
        except (ValueError, AttributeError):
            document = None
        if not isinstance(document, dict):
            self.logger.warning("Invalid detail response for %s", response.meta["doc_id"])
            return
        doc_id = str(document.get("id") or response.meta["doc_id"])
        if doc_id not in self.existing_ids:
            issued = date_from_portal(document.get("issueDate"))
            if issued is not None and issued < self.cutoff:
                return
        yield document_item(document, response.meta["doc_id"])
