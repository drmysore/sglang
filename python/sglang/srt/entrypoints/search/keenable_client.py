# SPDX-License-Identifier: Apache-2.0
import logging
from typing import Any, Optional

import msgspec

from sglang.srt.entrypoints.search.base import (
    SearchClient,
    SearchClientError,
    resolve_domain_filters,
    url_matches_domains,
)
from sglang.srt.environ import envs
from sglang.srt.utils import print_warning_once

logger = logging.getLogger(__name__)

KEENABLE_API_BASE_URL = "https://api.keenable.ai"
KEENABLE_MIN_RESULTS = 1
KEENABLE_MAX_RESULTS = 50
KEENABLE_DEFAULT_NUM_RESULTS = 10
KEENABLE_DEFAULT_TITLE = "SGLang"
KEENABLE_MAX_FETCH_URLS = 20
KEENABLE_PUBLIC_MAX_FETCH_URLS = 10


class KeenableClientError(SearchClientError):
    """Raised when a Keenable API request fails."""


class KeenableSearchConfig(msgspec.Struct, frozen=True, kw_only=True):
    num_results: int = KEENABLE_DEFAULT_NUM_RESULTS
    app_title: str = KEENABLE_DEFAULT_TITLE

    @classmethod
    def from_env(cls) -> "KeenableSearchConfig":
        num_results = envs.SGLANG_WEB_SEARCH_NUM_RESULTS.get()
        if not KEENABLE_MIN_RESULTS <= num_results <= KEENABLE_MAX_RESULTS:
            print_warning_once(
                f"Ignoring SGLANG_WEB_SEARCH_NUM_RESULTS={num_results!r}; Keenable "
                f"serves {KEENABLE_MIN_RESULTS} to {KEENABLE_MAX_RESULTS} results."
            )
            num_results = KEENABLE_DEFAULT_NUM_RESULTS
        title = (
            envs.SGLANG_KEENABLE_TITLE.get() or ""
        ).strip() or KEENABLE_DEFAULT_TITLE
        return cls(num_results=num_results, app_title=title)


def _format_page_error(error: Any) -> str:
    if isinstance(error, dict):
        message = error.get("message")
        code = error.get("code")
        if message and code:
            return f"{code}: {message}"
        return str(message or code or "Page could not be fetched.")
    return str(error) or "Page could not be fetched."


def _page_error(url: str, error: str) -> dict[str, Any]:
    # Keep errors out of ``text`` so browser.find never matches error messages.
    return {
        "url": url,
        "final_url": url,
        "title": "",
        "text": "",
        "summary": None,
        "error": error,
        "status_code": None,
    }


def _normalize_fetch_item(requested_url: str, item: dict[str, Any]) -> dict[str, Any]:
    if item.get("error"):
        return _page_error(requested_url, _format_page_error(item["error"]))
    return {
        "url": requested_url,
        "final_url": item.get("url") or requested_url,
        "title": item.get("title") or "",
        "text": item.get("content") or "",
        "summary": None,
        "error": None,
    }


class KeenableClient(SearchClient):
    provider = "Keenable"
    error_class = KeenableClientError

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        config: Optional[KeenableSearchConfig] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.api_key = (api_key or "").strip() or None
        self.is_keyless = self.api_key is None
        self.config = config or KeenableSearchConfig()
        super().__init__(base_url=base_url or KEENABLE_API_BASE_URL, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["X-API-Key"] = self.api_key
        else:
            headers["X-Keenable-Title"] = self.config.app_title
        return headers

    def _search_path(self) -> str:
        return "/v1/search/public" if self.is_keyless else "/v1/search"

    def _fetch_path(self) -> str:
        return "/v1/fetch/public" if self.is_keyless else "/v1/fetch"

    def _max_fetch_batch_size(self) -> int:
        return (
            KEENABLE_PUBLIC_MAX_FETCH_URLS
            if self.is_keyless
            else KEENABLE_MAX_FETCH_URLS
        )

    def _search_payload(
        self,
        query: str,
        *,
        num_results: int | None = None,
        allowed: list[str],
        excluded: list[str],
    ) -> dict[str, Any]:
        wanted = self.config.num_results if num_results is None else int(num_results)
        payload: dict[str, Any] = {
            "query": query,
            "max_results": max(KEENABLE_MIN_RESULTS, min(wanted, KEENABLE_MAX_RESULTS)),
        }
        if len(allowed) == 1:
            payload["site"] = allowed[0]
        if excluded:
            payload["exclude_domains"] = excluded
        return payload

    async def search(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del location  # Keenable search takes no structured location.
        filters = resolve_domain_filters(domains, exclude_domains)
        if filters is None:
            return {"results": []}
        allowed, excluded = filters
        payload = self._search_payload(
            query, num_results=num_results, allowed=allowed, excluded=excluded
        )
        data = await self._post(self._search_path(), payload)
        results = []
        for item in data.get("results") or []:
            if not isinstance(item, dict):
                continue
            url = item.get("url") or ""
            if allowed and not url_matches_domains(url, allowed):
                continue
            if excluded and url_matches_domains(url, excluded):
                continue
            snippet = item.get("snippet") or ""
            entry: dict[str, Any] = {
                "url": url,
                "title": item.get("title") or "",
                # The browser tool reads highlights first, then text.
                "highlights": [snippet] if snippet else [],
                "text": item.get("text") or "",
            }
            published_at = item.get("published_at")
            if published_at:
                entry["publishedDate"] = published_at
            results.append(entry)
        return {"results": results}

    async def contents(self, urls: list[str]) -> dict[str, Any]:
        if not urls:
            return {"results": []}
        batch_size = self._max_fetch_batch_size()
        path = self._fetch_path()
        results: list[dict[str, Any]] = []
        for start in range(0, len(urls), batch_size):
            chunk = urls[start : start + batch_size]
            data = await self._post(path, {"urls": chunk})
            raw_items = [
                item for item in (data.get("results") or []) if isinstance(item, dict)
            ]
            by_url = {
                item["url"]: item
                for item in raw_items
                if isinstance(item.get("url"), str)
            }
            for idx, url in enumerate(chunk):
                item = by_url.get(url)
                if item is None and idx < len(raw_items):
                    item = raw_items[idx]
                if item is None:
                    results.append(_page_error(url, "Page could not be fetched."))
                else:
                    results.append(_normalize_fetch_item(url, item))
        return {"results": results}

    def _format_error(self, status: int, response_text: str) -> SearchClientError:
        error = super()._format_error(status, response_text)
        if status == 401:
            if self.is_keyless:
                logger.warning(
                    "Web search rejected keyless access; set KEENABLE_API_KEY on "
                    "this server: %s",
                    error,
                )
            else:
                logger.warning(
                    "Web search rejected KEENABLE_API_KEY on this server: %s", error
                )
        elif status == 429 and self.is_keyless:
            logger.warning(
                "Web search keyless rate limit reached; set KEENABLE_API_KEY on "
                "this server for higher limits: %s",
                error,
            )
        return error
