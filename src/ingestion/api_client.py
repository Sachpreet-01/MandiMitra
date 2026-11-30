"""
MandiMitra 2.0
Reusable client for data.gov.in current and historical price resources.

Existing current-API calls remain backward compatible. Historical calls can
supply a different resource URL and exact-match filters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

import requests

from .config import Settings, settings as default_settings


class DataGovAPIError(RuntimeError):
    """Raised when a data.gov.in request fails or returns invalid data."""


class DataGovSnapshotChangedError(DataGovAPIError):
    """Raised when the reported total changes during pagination."""


@dataclass(frozen=True)
class APIPage:
    """One page of records returned by the API."""

    offset: int
    total: int
    records: list[dict[str, Any]]


class DataGovClient:
    """Small reusable HTTP client for data.gov.in resource endpoints."""

    def __init__(
        self,
        config: Settings | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config or default_settings
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (compatible; MandiMitra/2.0)",
            }
        )

    @staticmethod
    def _format_filters(filters: Mapping[str, Any] | None) -> dict[str, Any]:
        """Convert {'Arrival_Date': value} to data.gov.in filter parameters."""

        formatted: dict[str, Any] = {}
        if not filters:
            return formatted

        for key, value in filters.items():
            if value is None:
                continue
            key_text = str(key)
            if key_text.startswith("filters["):
                parameter_name = key_text
            else:
                parameter_name = f"filters[{key_text}]"
            formatted[parameter_name] = value

        return formatted

    def get_page(
        self,
        offset: int = 0,
        limit: int | None = None,
        *,
        filters: Mapping[str, Any] | None = None,
        api_url: str | None = None,
    ) -> APIPage:
        """Retrieve one page with retries and response validation.

        ``filters`` accepts field names such as ``{"Arrival_Date": "01/11/2025"}``.
        ``api_url`` defaults to the existing current-price resource.
        """

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        page_size = self.config.page_size if limit is None else limit
        if page_size <= 0:
            raise ValueError("Page size must be positive.")

        params: dict[str, Any] = {
            "api-key": self.config.api_key,
            "format": "json",
            "limit": page_size,
            "offset": offset,
        }
        params.update(self._format_filters(filters))

        endpoint = api_url or self.config.api_url
        max_attempts = max(1, self.config.max_retries)

        for attempt in range(1, max_attempts + 1):
            try:
                response = self.session.get(
                    endpoint,
                    params=params,
                    timeout=(self.config.connect_timeout, self.config.read_timeout),
                )
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                if attempt == max_attempts:
                    # Never include the request URL: the API key is a query parameter.
                    raise DataGovAPIError(
                        f"API connection failed at offset {offset}."
                    ) from None
                time.sleep(self.config.retry_backoff_seconds * attempt)
                continue

            if response.status_code == 429 or response.status_code >= 500:
                if attempt == max_attempts:
                    raise DataGovAPIError(
                        f"API returned HTTP {response.status_code} after {max_attempts} attempts."
                    )
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = max(0.0, float(retry_after))
                except (TypeError, ValueError):
                    delay = self.config.retry_backoff_seconds * attempt
                time.sleep(delay)
                continue

            if not response.ok:
                # Do not print response.url because it may contain the API key.
                raise DataGovAPIError(
                    f"API returned HTTP {response.status_code}: {response.text[:300]}"
                )

            try:
                payload = response.json()
            except ValueError:
                raise DataGovAPIError("API response was not valid JSON.") from None

            if not isinstance(payload, dict):
                raise DataGovAPIError("Unexpected API response structure.")

            records = payload.get("records")
            if not isinstance(records, list):
                raise DataGovAPIError("API response does not contain a records list.")

            try:
                total = int(payload["total"])
            except (KeyError, TypeError, ValueError):
                raise DataGovAPIError("API response contains an invalid total.") from None

            if total < 0:
                raise DataGovAPIError("API returned a negative record total.")
            if len(records) > page_size:
                raise DataGovAPIError("API returned more records than requested.")
            if any(not isinstance(record, dict) for record in records):
                raise DataGovAPIError("API records contain an unexpected non-object value.")

            return APIPage(offset=offset, total=total, records=records)

        raise DataGovAPIError("API request could not be completed.")

    def iter_pages(
        self,
        *,
        filters: Mapping[str, Any] | None = None,
        api_url: str | None = None,
        page_size: int | None = None,
        request_pause_seconds: float | None = None,
    ) -> Iterator[APIPage]:
        """Yield all pages, rejecting an API total that changes mid-download."""

        effective_page_size = self.config.page_size if page_size is None else page_size
        if effective_page_size <= 0:
            raise ValueError("Page size must be positive.")

        pause = (
            self.config.request_pause_seconds
            if request_pause_seconds is None
            else max(0.0, request_pause_seconds)
        )

        first_page = self.get_page(
            offset=0,
            limit=effective_page_size,
            filters=filters,
            api_url=api_url,
        )
        expected_total = first_page.total
        current_page = first_page
        current_offset = 0

        if expected_total == 0:
            return

        while True:
            if current_page.total != expected_total:
                raise DataGovSnapshotChangedError(
                    "API total changed during pagination. Restart this filtered download."
                )
            if not current_page.records:
                raise DataGovAPIError(
                    f"Unexpected empty page at offset {current_offset}."
                )

            yield current_page
            current_offset += len(current_page.records)

            if current_offset == expected_total:
                break
            if current_offset > expected_total:
                raise DataGovAPIError("Downloaded record count exceeded API total.")

            if pause:
                time.sleep(pause)

            current_page = self.get_page(
                offset=current_offset,
                limit=effective_page_size,
                filters=filters,
                api_url=api_url,
            )

    def fetch_all_records(self) -> list[dict[str, Any]]:
        """Return all records from the configured current resource in memory."""

        records: list[dict[str, Any]] = []
        for page in self.iter_pages():
            records.extend(page.records)
        return records
