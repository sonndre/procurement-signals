import json
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from app.ingestion import read_manifest_states
from app.ingestion.ted import TedSearchClient
from app.ingestion.ted_cross_reference import (
    TedCrossReferenceStatus,
    cross_reference_candidate_notice,
)
from app.signals.models import CandidateSignal, SourceDocument, SourceType

FETCHED_AT = datetime(2026, 1, 15, 8, 30, tzinfo=UTC)


def test_cross_reference_candidate_notice_finds_confident_published_match(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "notices": [
                    {
                        "publication-number": "123456-2026",
                        "notice-title": {
                            "nor": [
                                "Markedsundersøkelse, nytt IAM system "
                                "(Identity Access Management)"
                            ]
                        },
                        "buyer-name": {"nor": ["Fauske kommune"]},
                        "buyer-country": ["NOR"],
                        "notice-type": "pin-tran",
                        "publication-date": "2026-03-10+01:00",
                    }
                ],
                "totalNoticeCount": 1,
                "iterationNextToken": None,
                "timedOut": False,
            },
            headers={"ETag": '"cross-ref-match"'},
        )

    client = TedSearchClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(handler),
            base_url="https://api.ted.test",
        ),
    )

    result = cross_reference_candidate_notice(
        make_candidate(
            buyer="Fauske kommune",
            category="identity and access management",
        ),
        key_terms=("IAM", "tilgangsstyring", "Identity Access Management"),
        client=client,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert result.status == TedCrossReferenceStatus.MATCH_FOUND
    assert result.match_found is True
    assert result.notice is not None
    assert result.notice.publication_number == "123456-2026"
    assert result.notice.title == (
        "Markedsundersøkelse, nytt IAM system (Identity Access Management)"
    )
    assert result.notice.buyer == "Fauske kommune"
    assert result.notice.publication_date == date(2026, 3, 10)
    assert result.fetch_state.source_type == SourceType.TED_NOTICE
    assert read_manifest_states(tmp_path / "processed" / "manifest.jsonl") == [
        result.fetch_state
    ]
    request_body = requests[0].read().decode("utf-8")
    assert 'buyer-name~\\"Fauske kommune\\"' in request_body
    assert 'notice-title~\\"IAM\\"' in request_body
    assert 'notice-title~\\"tilgangsstyring\\"' in request_body


def test_cross_reference_candidate_notice_returns_no_match_when_no_notice_found(
    tmp_path: Path,
) -> None:
    client = TedSearchClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "notices": [],
                        "totalNoticeCount": 0,
                        "iterationNextToken": None,
                        "timedOut": False,
                    },
                )
            ),
            base_url="https://api.ted.test",
        ),
    )

    result = cross_reference_candidate_notice(
        make_candidate(
            buyer="Kristiansand kommune",
            category="network infrastructure",
        ),
        key_terms=("brannmur", "aksesspunkter"),
        client=client,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert result.status == TedCrossReferenceStatus.NO_PUBLISHED_NOTICE_FOUND
    assert result.match_found is False
    assert result.notice is None
    assert result.message == "no published notice found"


def test_cross_reference_candidate_notice_requires_confident_keyword_overlap(
    tmp_path: Path,
) -> None:
    client = TedSearchClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "notices": [
                            {
                                "publication-number": "654321-2026",
                                "notice-title": {
                                    "nor": [
                                        "Digitalisering av interne arbeidsprosesser"
                                    ]
                                },
                                "buyer-name": {"nor": ["Fauske kommune"]},
                                "buyer-country": ["NOR"],
                                "notice-type": "pin-tran",
                                "publication-date": "2026-04-15+01:00",
                            }
                        ],
                        "totalNoticeCount": 1,
                        "iterationNextToken": None,
                        "timedOut": False,
                    },
                )
            ),
            base_url="https://api.ted.test",
        ),
    )

    result = cross_reference_candidate_notice(
        make_candidate(
            buyer="Fauske kommune",
            category="identity and access management",
        ),
        key_terms=("IAM", "tilgangsstyring"),
        client=client,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert result.status == TedCrossReferenceStatus.NO_CONFIDENT_MATCH
    assert result.match_found is False
    assert result.notice is None
    assert result.message == "no confident match"


def test_default_search_omits_evidence_and_advice(tmp_path: Path) -> None:
    queries = []

    def handler(request: httpx.Request) -> httpx.Response:
        queries.append(json.loads(request.content)["query"])
        return httpx.Response(200, json={"notices": []})

    client = TedSearchClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(handler),
            base_url="https://api.ted.test",
        )
    )
    candidate = make_candidate(buyer="Example kommune", category="IAM").model_copy(
        update={"rationale": "Internal assessment", "suggested_action": "Check sources"}
    )
    options = {
        "client": client,
        "raw_root": tmp_path / "raw",
        "manifest_path": tmp_path / "manifest.jsonl",
    }
    cross_reference_candidate_notice(candidate, **options)
    with pytest.raises(ValueError, match="key term"):
        cross_reference_candidate_notice(
            candidate.model_copy(update={"category": None}), **options
        )
    assert queries == [
        'buyer-country=NOR AND buyer-name~"Example kommune" AND (notice-title~"IAM")'
    ]


def make_candidate(
    *,
    buyer: str,
    category: str,
) -> CandidateSignal:
    return CandidateSignal(
        source=SourceDocument(
            title="Example budget",
            source_type=SourceType.BUDGET,
            buyer=buyer,
            source_file="data/raw/test/example.md",
        ),
        source_type=SourceType.BUDGET,
        buyer=buyer,
        category=category,
        evidence_quote="Example evidence.",
    )
