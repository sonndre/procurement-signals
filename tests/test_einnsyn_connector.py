from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.ingestion import read_manifest_states
from app.ingestion.einnsyn import EInnsynClient
from app.signals.models import SourceType

FETCHED_AT = datetime(2026, 1, 15, 8, 30, tzinfo=UTC)


def test_search_journalposts_stores_raw_response_and_returns_leads(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "entity": "Journalpost",
                        "id": "jp_01jh532p3ve6haq7n53xgpqayh",
                        "externalId": "external-2026-1",
                        "journalenhet": "enh_01j73r5z2dffdv1sz5tyddydrx",
                        "slug": "markedsundersokelse-iam-system",
                        "offentligTittel": "Markedsundersokelse IAM-system",
                        "publisertDato": "2026-01-10T12:00:00Z",
                        "oppdatertDato": "2026-01-11T12:00:00Z",
                        "journaldato": "2026-01-09",
                        "administrativEnhetObjekt": {
                            "entity": "Enhet",
                            "id": "enh_01jh532p50epvvcjfv8xrzzwp5",
                            "navn": "Eidsvoll kommune",
                        },
                    },
                    {
                        "entity": "Journalpost",
                        "id": "jp_01jhh2zv44w58x1m6f8ctv3x71",
                        "externalId": "external-2026-2",
                        "journalenhet": "enh_01j73r5z2dffdv1sz5tyddydrx",
                        "slug": "anskaffelse",
                        "offentligTittel": "Anskaffelse",
                        "publisertDato": "2026-01-12T12:00:00Z",
                        "oppdatertDato": "2026-01-13T12:00:00Z",
                        "journaldato": "2026-01-12",
                        "administrativEnhetObjekt": ("enh_01j73r5z2dffdv1sz5tyddydrx"),
                    },
                ],
                "next": None,
                "previous": None,
            },
            headers={
                "ETag": '"page-1"',
                "Last-Modified": "Mon, 12 Jan 2026 10:00:00 GMT",
            },
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.einnsyn.test",
    )
    client = EInnsynClient(
        http_client=http_client,
        user_agent="procurement-signals-test/1.0",
    )

    result = client.search_journalposts(
        "IAM",
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        limit=10,
        fetched_at=FETCHED_AT,
    )

    assert len(requests) == 1
    assert requests[0].url.path == "/search"
    assert requests[0].url.params["query"] == "IAM"
    assert requests[0].url.params["entity"] == "Journalpost"
    assert requests[0].url.params["limit"] == "10"
    assert requests[0].url.params["expand"] == "administrativEnhetObjekt"
    assert "API-KEY" not in requests[0].headers
    assert requests[0].headers["User-Agent"] == "procurement-signals-test/1.0"

    assert not result.not_modified
    assert result.fetch_state.source_name == "einnsyn"
    assert result.fetch_state.source_type == SourceType.POSTJOURNAL
    assert result.fetch_state.etag == '"page-1"'
    assert result.fetch_state.last_modified == "Mon, 12 Jan 2026 10:00:00 GMT"
    assert Path(result.fetch_state.raw_path).read_bytes().startswith(b'{"items":')

    assert len(result.leads) == 2
    lead = result.leads[0]
    assert lead.source_name == "einnsyn"
    assert lead.source_type == SourceType.POSTJOURNAL
    assert lead.external_id == "jp_01jh532p3ve6haq7n53xgpqayh"
    assert lead.title == "Markedsundersokelse IAM-system"
    assert lead.buyer == "Eidsvoll kommune"
    assert lead.published_at == datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    assert lead.source_url == (
        "https://api.einnsyn.test/journalpost/jp_01jh532p3ve6haq7n53xgpqayh"
    )
    assert lead.raw_fetch_state == result.fetch_state

    unexpanded_buyer_lead = result.leads[1]
    assert unexpanded_buyer_lead.external_id == "jp_01jhh2zv44w58x1m6f8ctv3x71"
    assert unexpanded_buyer_lead.title == "Anskaffelse"
    assert unexpanded_buyer_lead.buyer is None

    assert read_manifest_states(tmp_path / "processed" / "manifest.jsonl") == [
        result.fetch_state
    ]


def test_search_journalposts_reuses_fetch_state_on_not_modified(
    tmp_path: Path,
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
                json={
                    "items": [
                        {
                            "entity": "Journalpost",
                            "id": "jp_01jh532p3ve6haq7n53xgpqayh",
                            "externalId": "external-2026-1",
                            "journalenhet": "enh_01j73r5z2dffdv1sz5tyddydrx",
                            "slug": "markedsundersokelse-iam-system",
                            "offentligTittel": "Markedsundersokelse IAM-system",
                            "publisertDato": "2026-01-10T12:00:00Z",
                            "oppdatertDato": "2026-01-11T12:00:00Z",
                            "journaldato": "2026-01-09",
                            "administrativEnhetObjekt": (
                                "enh_01j73r5z2dffdv1sz5tyddydrx"
                            ),
                        }
                    ],
                    "next": None,
                },
                headers={
                    "ETag": '"same-page"',
                    "Last-Modified": "Mon, 12 Jan 2026 10:00:00 GMT",
                },
            )
        return httpx.Response(304)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.einnsyn.test",
    )
    client = EInnsynClient(http_client=http_client)
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    first_result = client.search_journalposts(
        "IAM",
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=FETCHED_AT,
    )
    second_result = client.search_journalposts(
        "IAM",
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=datetime(2026, 1, 16, 8, 30, tzinfo=UTC),
    )

    assert requests[1].headers["If-None-Match"] == '"same-page"'
    assert requests[1].headers["If-Modified-Since"] == ("Mon, 12 Jan 2026 10:00:00 GMT")
    assert second_result.not_modified
    assert second_result.fetch_state == first_result.fetch_state
    assert second_result.leads == ()
    assert read_manifest_states(manifest_path) == [first_result.fetch_state]


def test_search_journalposts_allows_expand_override(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "items": [],
                "next": None,
                "previous": None,
            },
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.einnsyn.test",
    )
    client = EInnsynClient(http_client=http_client)

    client.search_journalposts(
        "IAM",
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        expand="saksmappe.administrativEnhetObjekt",
        fetched_at=FETCHED_AT,
    )

    assert requests[0].url.params["expand"] == "saksmappe.administrativEnhetObjekt"


def test_search_journalposts_rejects_unexpected_response_shape(
    tmp_path: Path,
) -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"items": "not-a-list"})
        ),
        base_url="https://api.einnsyn.test",
    )
    client = EInnsynClient(http_client=http_client)

    with pytest.raises(ValueError, match="items must be a list"):
        client.search_journalposts(
            "IAM",
            raw_root=tmp_path / "raw",
            manifest_path=tmp_path / "processed" / "manifest.jsonl",
            fetched_at=FETCHED_AT,
        )
