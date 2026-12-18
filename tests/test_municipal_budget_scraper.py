from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.ingestion import read_manifest_states
from app.ingestion.municipal_budgets import (
    BudgetFetchStatus,
    MunicipalBudgetPdfScraper,
    MunicipalBudgetPdfSource,
)
from app.signals.models import SourceType

FETCHED_AT = datetime(2026, 1, 15, 8, 30, tzinfo=UTC)
PDF_BYTES = b"%PDF-1.4\n% tiny municipal budget fixture\n%%EOF"
EXTRACTED_BUDGET_TEXT = (
    "Kristiansand kommune legger fram okonomiplan og budsjett for 2026-2029. "
    "Dokumentet inneholder investeringslinjer, driftstiltak og tallgrunnlag."
)


def test_budget_pdf_scraper_fetches_pdf_and_stores_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=PDF_BYTES,
            headers={
                "Content-Type": "application/pdf",
                "ETag": '"budget-1"',
                "Last-Modified": "Mon, 12 Jan 2026 10:00:00 GMT",
            },
        )

    monkeypatch.setattr(
        "app.ingestion.municipal_budgets.extract_pdf_text_from_bytes",
        lambda content: EXTRACTED_BUDGET_TEXT,
    )
    scraper = MunicipalBudgetPdfScraper(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        user_agent="procurement-signals-test/1.0",
        same_host_delay_seconds=0,
    )
    source = MunicipalBudgetPdfSource(
        municipality="Kristiansand kommune",
        source_url="https://www.kristiansand.kommune.no/budget.pdf",
    )
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    result = scraper.fetch_source(
        source,
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=FETCHED_AT,
    )

    assert len(requests) == 1
    assert requests[0].headers["Accept"] == "application/pdf, */*"
    assert requests[0].headers["User-Agent"] == "procurement-signals-test/1.0"
    assert result.status == BudgetFetchStatus.FETCHED
    assert result.fetch_state is not None
    assert result.fetch_state.source_name == "municipal-budget-pdf"
    assert result.fetch_state.source_url == source.source_url
    assert result.fetch_state.source_type == SourceType.BUDGET
    assert result.fetch_state.etag == '"budget-1"'
    assert result.fetch_state.last_modified == "Mon, 12 Jan 2026 10:00:00 GMT"
    assert Path(result.fetch_state.raw_path).read_bytes() == PDF_BYTES
    assert read_manifest_states(manifest_path) == [result.fetch_state]


def test_budget_pdf_scraper_reuses_fetch_state_on_not_modified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        requests.append(request)
        if call_count == 1:
            return httpx.Response(
                200,
                content=PDF_BYTES,
                headers={
                    "ETag": '"same-budget"',
                    "Last-Modified": "Mon, 12 Jan 2026 10:00:00 GMT",
                },
            )
        return httpx.Response(304)

    monkeypatch.setattr(
        "app.ingestion.municipal_budgets.extract_pdf_text_from_bytes",
        lambda content: EXTRACTED_BUDGET_TEXT,
    )
    scraper = MunicipalBudgetPdfScraper(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        same_host_delay_seconds=0,
    )
    source = MunicipalBudgetPdfSource(
        municipality="Stange kommune",
        source_url="https://www.stange.kommune.no/budget.pdf",
    )
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    first_result = scraper.fetch_source(
        source,
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=FETCHED_AT,
    )
    second_result = scraper.fetch_source(
        source,
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=datetime(2026, 1, 16, 8, 30, tzinfo=UTC),
    )

    assert requests[1].headers["If-None-Match"] == '"same-budget"'
    assert requests[1].headers["If-Modified-Since"] == ("Mon, 12 Jan 2026 10:00:00 GMT")
    assert second_result.status == BudgetFetchStatus.SKIPPED_UNCHANGED
    assert second_result.not_modified
    assert second_result.fetch_state == first_result.fetch_state
    assert read_manifest_states(manifest_path) == [first_result.fetch_state]


def test_budget_pdf_scraper_skips_same_content_hash_without_restoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=PDF_BYTES,
            headers={"ETag": f'"budget-{len(requests)}"'},
        )

    monkeypatch.setattr(
        "app.ingestion.municipal_budgets.extract_pdf_text_from_bytes",
        lambda content: EXTRACTED_BUDGET_TEXT,
    )
    scraper = MunicipalBudgetPdfScraper(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        same_host_delay_seconds=0,
    )
    source = MunicipalBudgetPdfSource(
        municipality="Lillestrøm kommune",
        source_url="https://www.lillestrom.kommune.no/budget.pdf",
    )
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    first_result = scraper.fetch_source(
        source,
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=FETCHED_AT,
    )
    second_result = scraper.fetch_source(
        source,
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=datetime(2026, 1, 16, 8, 30, tzinfo=UTC),
    )

    assert second_result.status == BudgetFetchStatus.SKIPPED_UNCHANGED
    assert not second_result.not_modified
    assert second_result.message == "content hash unchanged"
    assert second_result.fetch_state == first_result.fetch_state
    assert read_manifest_states(manifest_path) == [first_result.fetch_state]


def test_budget_pdf_scraper_flags_empty_pdf_text_without_storing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.ingestion.municipal_budgets.extract_pdf_text_from_bytes",
        lambda content: "  \n",
    )
    scraper = MunicipalBudgetPdfScraper(
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=PDF_BYTES)
            )
        ),
        same_host_delay_seconds=0,
    )
    source = MunicipalBudgetPdfSource(
        municipality="Kristiansand kommune",
        source_url="https://www.kristiansand.kommune.no/budget.pdf",
    )
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    with pytest.warns(RuntimeWarning, match="empty or near-empty"):
        result = scraper.fetch_source(
            source,
            raw_root=tmp_path / "raw",
            manifest_path=manifest_path,
            fetched_at=FETCHED_AT,
        )

    assert result.status == BudgetFetchStatus.FAILED
    assert result.fetch_state is None
    assert result.message is not None
    assert "empty or near-empty" in result.message
    assert read_manifest_states(manifest_path) == []


def test_budget_pdf_scraper_uses_stange_crawl_delay() -> None:
    scraper = MunicipalBudgetPdfScraper(same_host_delay_seconds=0)

    assert scraper.delay_for_host("www.stange.kommune.no") == 5.0
    assert scraper.delay_for_host("www.kristiansand.kommune.no") == 0
