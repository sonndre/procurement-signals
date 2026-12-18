from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from enum import StrEnum
from io import BytesIO
from pathlib import Path
from typing import Annotated, Sequence
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, StringConstraints
from pypdf import PdfReader

from app.ingestion.storage import (
    FetchState,
    build_conditional_headers,
    content_matches_state,
    latest_fetch_state,
    response_is_not_modified,
    store_raw_document,
)
from app.signals.models import SourceType

NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]

DEFAULT_USER_AGENT = "procurement-signals/0.1"
MUNICIPAL_BUDGET_SOURCE_NAME = "municipal-budget-pdf"
DEFAULT_SAME_HOST_DELAY_SECONDS = 1.0
MIN_EXTRACTED_TEXT_CHARS = 80
CRAWL_DELAY_SECONDS_BY_HOST = {
    "www.stange.kommune.no": 5.0,
}


class BudgetFetchStatus(StrEnum):
    FETCHED = "fetched"
    SKIPPED_UNCHANGED = "skipped_unchanged"
    FAILED = "failed"


class MunicipalBudgetPdfSource(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    municipality: NonEmptyString
    source_url: NonEmptyString
    source_type: SourceType = SourceType.BUDGET


class MunicipalBudgetFetchResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    municipality: NonEmptyString
    source_url: NonEmptyString
    status: BudgetFetchStatus
    fetch_state: FetchState | None = None
    not_modified: bool = False
    message: NonEmptyString | None = None


class MunicipalBudgetRunSummary(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    results: tuple[MunicipalBudgetFetchResult, ...]

    @property
    def fetched(self) -> int:
        return count_status(self.results, BudgetFetchStatus.FETCHED)

    @property
    def skipped_unchanged(self) -> int:
        return count_status(self.results, BudgetFetchStatus.SKIPPED_UNCHANGED)

    @property
    def failed(self) -> int:
        return count_status(self.results, BudgetFetchStatus.FAILED)


DEFAULT_BUDGET_PDF_SOURCES = {
    "bergen": MunicipalBudgetPdfSource(
        municipality="Bergen kommune",
        source_url="https://www.bergen.kommune.no/api/rest/filer/V69301062",
    ),
    "bodo": MunicipalBudgetPdfSource(
        municipality="Bodø kommune",
        source_url=(
            "https://bodo.kommune.no/_f/p1/"
            "ie3c008f4-ed12-484d-ae41-8c106e254d57/"
            "kommunedirektorens-forslag-til-budsjett-2026-og-ok-plan-26-29-"
            "tekstformat.pdf"
        ),
    ),
    "kristiansand": MunicipalBudgetPdfSource(
        municipality="Kristiansand kommune",
        source_url=(
            "https://www.kristiansand.kommune.no/contentassets/"
            "712daaa8832d482180d6d7cfd9ef1c38/"
            "okonomiplan-2026-2029---kristiansand-kommune.pdf"
        ),
    ),
    "lillestrom": MunicipalBudgetPdfSource(
        municipality="Lillestrøm kommune",
        source_url=(
            "https://www.lillestrom.kommune.no/globalassets/pdf/"
            "politikk-og-administrasjon/handlings--og-okonomiplan-2026.pdf"
        ),
    ),
    "stange": MunicipalBudgetPdfSource(
        municipality="Stange kommune",
        source_url=(
            "https://www.stange.kommune.no/getfile.php/13109634-1735804025/"
            "Stange%20kommune/FILER%20OG%20DOKUMENTER/"
            "Sentrale%20planer%20og%20styringsdokumenter/"
            "Vedtatt%20%C3%B8konomi%20og%20handlingsplan%202025-2028.pdf"
        ),
    ),
    "trondheim": MunicipalBudgetPdfSource(
        municipality="Trondheim kommune",
        source_url=(
            "https://www.trondheim.kommune.no/contentassets/"
            "eeb1e076e212418cbb95cbae32aba401/"
            "byradets-forslag-til-handlings--og-okonomiplan-2026-2029--"
            "budsjett-2026-6.pdf"
        ),
    ),
}


class MunicipalBudgetPdfScraper:
    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        same_host_delay_seconds: float = DEFAULT_SAME_HOST_DELAY_SECONDS,
        crawl_delay_seconds_by_host: dict[str, float] | None = None,
    ) -> None:
        self.http_client = http_client or httpx.Client()
        self.user_agent = user_agent
        self.same_host_delay_seconds = same_host_delay_seconds
        self.crawl_delay_seconds_by_host = (
            crawl_delay_seconds_by_host or CRAWL_DELAY_SECONDS_BY_HOST
        )
        self._last_request_at_by_host: dict[str, float] = {}

    def fetch_all(
        self,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        municipalities: Sequence[str] | None = None,
        fetched_at: datetime | None = None,
    ) -> MunicipalBudgetRunSummary:
        selected_sources = select_sources(municipalities)
        results = tuple(
            self.fetch_source(
                source,
                raw_root=raw_root,
                manifest_path=manifest_path,
                fetched_at=fetched_at,
            )
            for source in selected_sources
        )
        return MunicipalBudgetRunSummary(results=results)

    def fetch_source(
        self,
        source: MunicipalBudgetPdfSource,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        fetched_at: datetime | None = None,
    ) -> MunicipalBudgetFetchResult:
        try:
            return self._fetch_source(
                source,
                raw_root=raw_root,
                manifest_path=manifest_path,
                fetched_at=fetched_at,
            )
        except Exception as error:
            message = f"{source.municipality}: budget PDF fetch failed: {error}"
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            return MunicipalBudgetFetchResult(
                municipality=source.municipality,
                source_url=source.source_url,
                status=BudgetFetchStatus.FAILED,
                message=message,
            )

    def _fetch_source(
        self,
        source: MunicipalBudgetPdfSource,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        fetched_at: datetime | None = None,
    ) -> MunicipalBudgetFetchResult:
        previous_state = latest_fetch_state(manifest_path, source.source_url)
        request = self.http_client.build_request(
            "GET",
            source.source_url,
            headers=self.build_headers(previous_state),
        )

        self.wait_for_host(source.source_url)
        response = self.http_client.send(request)
        self.record_request_time(source.source_url)
        if response_is_not_modified(response.status_code):
            if previous_state is None:
                raise ValueError("received 304 without a previous fetch state")
            return MunicipalBudgetFetchResult(
                municipality=source.municipality,
                source_url=source.source_url,
                status=BudgetFetchStatus.SKIPPED_UNCHANGED,
                fetch_state=previous_state,
                not_modified=True,
                message="not modified",
            )

        response.raise_for_status()
        if content_matches_state(response.content, previous_state):
            return MunicipalBudgetFetchResult(
                municipality=source.municipality,
                source_url=source.source_url,
                status=BudgetFetchStatus.SKIPPED_UNCHANGED,
                fetch_state=previous_state,
                message="content hash unchanged",
            )

        validate_pdf_text_is_usable(
            response.content,
            source=source,
        )
        fetch_state = store_raw_document(
            raw_root,
            manifest_path,
            source_name=MUNICIPAL_BUDGET_SOURCE_NAME,
            source_url=source.source_url,
            source_type=source.source_type,
            content=response.content,
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
            fetched_at=fetched_at,
            suffix=".pdf",
        )
        return MunicipalBudgetFetchResult(
            municipality=source.municipality,
            source_url=source.source_url,
            status=BudgetFetchStatus.FETCHED,
            fetch_state=fetch_state,
        )

    def build_headers(self, previous_state: FetchState | None) -> dict[str, str]:
        return {
            "Accept": "application/pdf, */*",
            "User-Agent": self.user_agent,
            **build_conditional_headers(previous_state),
        }

    def wait_for_host(self, source_url: str) -> None:
        host = host_from_url(source_url)
        if host is None:
            return
        last_request_at = self._last_request_at_by_host.get(host)
        if last_request_at is None:
            return

        elapsed = time.monotonic() - last_request_at
        delay = self.delay_for_host(host)
        if elapsed < delay:
            time.sleep(delay - elapsed)

    def record_request_time(self, source_url: str) -> None:
        host = host_from_url(source_url)
        if host is not None:
            self._last_request_at_by_host[host] = time.monotonic()

    def delay_for_host(self, host: str) -> float:
        return self.crawl_delay_seconds_by_host.get(
            host,
            self.same_host_delay_seconds,
        )


def select_sources(
    municipalities: Sequence[str] | None,
) -> tuple[MunicipalBudgetPdfSource, ...]:
    if municipalities is None:
        return tuple(DEFAULT_BUDGET_PDF_SOURCES.values())

    selected = []
    for municipality in municipalities:
        key = municipality.strip().lower()
        try:
            selected.append(DEFAULT_BUDGET_PDF_SOURCES[key])
        except KeyError as error:
            valid_keys = ", ".join(sorted(DEFAULT_BUDGET_PDF_SOURCES))
            raise ValueError(
                f"unknown municipality {municipality!r}; valid: {valid_keys}"
            ) from error
    return tuple(selected)


def validate_pdf_text_is_usable(
    content: bytes,
    *,
    source: MunicipalBudgetPdfSource,
    minimum_text_chars: int = MIN_EXTRACTED_TEXT_CHARS,
) -> None:
    extracted_text = extract_pdf_text_from_bytes(content)
    non_whitespace_chars = sum(1 for char in extracted_text if not char.isspace())
    if non_whitespace_chars < minimum_text_chars:
        raise ValueError(
            f"extracted PDF text is empty or near-empty "
            f"({non_whitespace_chars} chars) for {source.municipality}"
        )


def extract_pdf_text_from_bytes(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    page_texts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            page_texts.append(page_text)
    return "\n".join(page_texts)


def host_from_url(source_url: str) -> str | None:
    return urlsplit(source_url).hostname


def count_status(
    results: tuple[MunicipalBudgetFetchResult, ...],
    status: BudgetFetchStatus,
) -> int:
    return sum(1 for result in results if result.status == status)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch configured municipal budget PDFs into raw storage.",
    )
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--manifest-path", default="data/processed/raw_manifest.jsonl")
    parser.add_argument(
        "--municipality",
        action="append",
        choices=sorted(DEFAULT_BUDGET_PDF_SOURCES),
        help="Municipality key to fetch. Repeatable. Defaults to all configured PDFs.",
    )
    args = parser.parse_args(argv)

    summary = MunicipalBudgetPdfScraper().fetch_all(
        raw_root=args.raw_root,
        manifest_path=args.manifest_path,
        municipalities=args.municipality,
    )
    print(json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 1 if summary.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
