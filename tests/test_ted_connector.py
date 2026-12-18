from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from app.ingestion import read_manifest_states
from app.ingestion.ted import TED_SOURCE_NAME, ExpiryAnchor, TedSearchClient
from app.signals.models import ConfidenceLevel, SourceType

FETCHED_AT = datetime(2026, 1, 15, 8, 30, tzinfo=UTC)


AWARD_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <CODED_DATA_SECTION>
    <NOTICE_DATA>
      <NO_DOC_OJS>2024/S 001-000701</NO_DOC_OJS>
    </NOTICE_DATA>
  </CODED_DATA_SECTION>
  <FORM_SECTION>
    <F03_2014>
      <AWARD_CONTRACT>
        <AWARDED_CONTRACT>
          <DATE_CONCLUSION_CONTRACT>2024-01-02</DATE_CONCLUSION_CONTRACT>
        </AWARDED_CONTRACT>
      </AWARD_CONTRACT>
      <COMPLEMENTARY_INFO>
        <REF_NOTICE>
          <NO_DOC_OJS>2023/S 160-506407</NO_DOC_OJS>
        </REF_NOTICE>
      </COMPLEMENTARY_INFO>
    </F03_2014>
  </FORM_SECTION>
</TED_EXPORT>
"""

ORIGINAL_TENDER_MONTH_DURATION_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <FORM_SECTION>
    <F02_2014>
      <OBJECT_CONTRACT>
        <OBJECT_DESCR>
          <DURATION TYPE="MONTH">36</DURATION>
          <NO_RENEWAL/>
          <NO_OPTIONS/>
        </OBJECT_DESCR>
      </OBJECT_CONTRACT>
    </F02_2014>
  </FORM_SECTION>
</TED_EXPORT>
"""

ORIGINAL_TENDER_EXPLICIT_END_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <FORM_SECTION>
    <F02_2014>
      <OBJECT_CONTRACT>
        <OBJECT_DESCR>
          <DATE_START>2024-02-01</DATE_START>
          <DATE_END>2026-06-30</DATE_END>
          <DURATION TYPE="MONTH">28</DURATION>
          <NO_RENEWAL/>
          <NO_OPTIONS/>
        </OBJECT_DESCR>
      </OBJECT_CONTRACT>
    </F02_2014>
  </FORM_SECTION>
</TED_EXPORT>
"""

ORIGINAL_TENDER_END_WITHOUT_DURATION_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <FORM_SECTION>
    <F02_2014>
      <OBJECT_CONTRACT>
        <OBJECT_DESCR>
          <DATE_END>2026-06-30</DATE_END>
          <NO_RENEWAL/>
          <NO_OPTIONS/>
        </OBJECT_DESCR>
      </OBJECT_CONTRACT>
    </F02_2014>
  </FORM_SECTION>
</TED_EXPORT>
"""

ORIGINAL_TENDER_WITH_OPTIONS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <FORM_SECTION>
    <F02_2014>
      <OBJECT_CONTRACT>
        <OBJECT_DESCR>
          <DURATION TYPE="MONTH">36</DURATION>
          <RENEWAL/>
          <OPTIONS/>
        </OBJECT_DESCR>
      </OBJECT_CONTRACT>
    </F02_2014>
  </FORM_SECTION>
</TED_EXPORT>
"""

ORIGINAL_TENDER_DAY_DURATION_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <FORM_SECTION>
    <F02_2014>
      <OBJECT_CONTRACT>
        <OBJECT_DESCR>
          <DURATION TYPE="DAY">45</DURATION>
          <NO_RENEWAL/>
          <NO_OPTIONS/>
        </OBJECT_DESCR>
      </OBJECT_CONTRACT>
    </F02_2014>
  </FORM_SECTION>
</TED_EXPORT>
"""

AWARD_XML_WITH_COMPOSITE_AWARD_DATE = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <CODED_DATA_SECTION>
    <NOTICE_DATA>
      <REF_NOTICE>
        <NO_DOC_OJS>2015/S 235-427057</NO_DOC_OJS>
      </REF_NOTICE>
    </NOTICE_DATA>
  </CODED_DATA_SECTION>
  <FORM_SECTION>
    <CONTRACT_AWARD>
      <FD_CONTRACT_AWARD>
        <AWARD_OF_CONTRACT>
          <CONTRACT_AWARD_DATE>
            <DAY>31</DAY>
            <MONTH>03</MONTH>
            <YEAR>2016</YEAR>
          </CONTRACT_AWARD_DATE>
        </AWARD_OF_CONTRACT>
      </FD_CONTRACT_AWARD>
    </CONTRACT_AWARD>
  </FORM_SECTION>
</TED_EXPORT>
"""

ORIGINAL_TENDER_WITH_MONTHS_AND_RENEWAL_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <FORM_SECTION>
    <CONTRACT>
      <FD_CONTRACT>
        <OBJECT_CONTRACT_INFORMATION>
          <QUANTITY_SCOPE>
            <NO_OPTIONS/>
            <RECURRENT_CONTRACT>
              <NUMBER_POSSIBLE_RENEWALS>2</NUMBER_POSSIBLE_RENEWALS>
            </RECURRENT_CONTRACT>
          </QUANTITY_SCOPE>
          <PERIOD_WORK_DATE_STARTING>
            <MONTHS>048</MONTHS>
          </PERIOD_WORK_DATE_STARTING>
        </OBJECT_CONTRACT_INFORMATION>
      </FD_CONTRACT>
    </CONTRACT>
  </FORM_SECTION>
</TED_EXPORT>
"""


def test_search_norway_award_notices_posts_body_and_stores_raw_response(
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
                        "publication-number": "701-2024",
                        "notice-type": "can-standard",
                        "buyer-country": ["NOR"],
                        "buyer-name": {"eng": ["Ovre Romerike Innkjopssamarbeid"]},
                        "publication-date": "2024-01-02+01:00",
                        "notice-title": {"eng": "Norway-Jessheim: Motor vehicles"},
                        "links": {
                            "xml": {
                                "MUL": "https://ted.europa.eu/en/notice/701-2024/xml"
                            }
                        },
                    }
                ],
                "totalNoticeCount": 1,
                "iterationNextToken": None,
                "timedOut": False,
            },
            headers={
                "ETag": '"ted-page-1"',
                "Last-Modified": "Mon, 12 Jan 2026 10:00:00 GMT",
            },
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.ted.test",
    )
    client = TedSearchClient(
        http_client=http_client,
        user_agent="procurement-signals-test/1.0",
    )

    result = client.search_norway_award_notices(
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        limit=1,
        fetched_at=FETCHED_AT,
    )

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert request.url.path == "/v3/notices/search"
    assert request.headers["Accept"] == "application/json"
    assert request.headers["Content-Type"] == "application/json"
    assert request.headers["User-Agent"] == "procurement-signals-test/1.0"

    request_body = request.read().decode("utf-8")
    assert '"query":"buyer-country=NOR AND notice-type=can-standard"' in request_body
    assert '"publication-number"' in request_body
    assert '"contract-conclusion-date"' in request_body
    assert '"contract-duration-period-lot"' in request_body
    assert '"limit":1' in request_body
    assert '"scope":"ALL"' in request_body
    assert '"paginationMode":"PAGE_NUMBER"' in request_body

    assert not result.not_modified
    assert result.raw_payload is not None
    assert result.raw_payload["notices"][0]["publication-number"] == "701-2024"
    assert result.fetch_state.source_name == TED_SOURCE_NAME
    assert result.fetch_state.source_type == SourceType.AWARD_NOTICE
    assert result.fetch_state.etag == '"ted-page-1"'
    assert result.fetch_state.last_modified == "Mon, 12 Jan 2026 10:00:00 GMT"
    assert result.fetch_state.source_url.startswith(
        "https://api.ted.test/v3/notices/search?request_sha256="
    )
    assert Path(result.fetch_state.raw_path).read_bytes().startswith(b'{"notices":')
    assert read_manifest_states(tmp_path / "processed" / "manifest.jsonl") == [
        result.fetch_state
    ]


def test_search_norway_award_notices_reuses_fetch_state_on_not_modified(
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
                    "notices": [],
                    "totalNoticeCount": 0,
                    "iterationNextToken": None,
                    "timedOut": False,
                },
                headers={
                    "ETag": '"same-ted-page"',
                    "Last-Modified": "Tue, 13 Jan 2026 10:00:00 GMT",
                },
            )
        return httpx.Response(304)

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.ted.test",
    )
    client = TedSearchClient(http_client=http_client)
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    first_result = client.search_norway_award_notices(
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=FETCHED_AT,
    )
    second_result = client.search_norway_award_notices(
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=datetime(2026, 1, 16, 8, 30, tzinfo=UTC),
    )

    assert requests[1].headers["If-None-Match"] == '"same-ted-page"'
    assert requests[1].headers["If-Modified-Since"] == ("Tue, 13 Jan 2026 10:00:00 GMT")
    assert second_result.not_modified
    assert second_result.fetch_state == first_result.fetch_state
    assert second_result.raw_payload is None
    assert read_manifest_states(manifest_path) == [first_result.fetch_state]


def test_search_norway_award_notices_keys_fetch_state_by_request_body(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "notices": [],
                "totalNoticeCount": 0,
                "iterationNextToken": None,
                "timedOut": False,
            },
            headers={"ETag": '"first-body"'},
        )

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.ted.test",
    )
    client = TedSearchClient(http_client=http_client)
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    client.search_norway_award_notices(
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fields=("publication-number",),
        fetched_at=FETCHED_AT,
    )
    client.search_norway_award_notices(
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fields=("publication-number", "buyer-country"),
        fetched_at=datetime(2026, 1, 16, 8, 30, tzinfo=UTC),
    )

    assert "If-None-Match" not in requests[1].headers
    states = read_manifest_states(manifest_path)
    assert len(states) == 2
    assert states[0].source_url != states[1].source_url


def test_enrich_award_expiry_uses_referenced_tender_duration(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=ORIGINAL_TENDER_MONTH_DURATION_XML,
            headers={
                "ETag": '"tender-xml"',
                "Last-Modified": "Wed, 14 Jan 2026 10:00:00 GMT",
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = TedSearchClient(
        http_client=http_client,
        notice_base_url="https://ted.europa.test",
    )

    award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert requests[0].url == "https://ted.europa.test/en/notice/506407-2023/xml"
    assert requests[0].headers["User-Agent"] == "procurement-signals/0.1"
    assert requests[0].headers["Accept"] == "application/xml, text/xml, */*"
    assert award_notice.referenced_tender_publication_number == "506407-2023"
    assert award_notice.date_conclusion_contract == date(2024, 1, 2)
    assert award_notice.inferred_expiry_date == date(2027, 1, 2)
    assert award_notice.expiry_anchor == ExpiryAnchor.CONCLUSION_PLUS_DURATION
    assert award_notice.expiry_confidence == ConfidenceLevel.LOW
    assert award_notice.duration_value == 36
    assert award_notice.duration_unit == "month"
    assert not award_notice.renewal_present
    assert not award_notice.options_present
    assert award_notice.original_tender_fetch_state is not None
    assert Path(award_notice.original_tender_fetch_state.raw_path).read_bytes() == (
        ORIGINAL_TENDER_MONTH_DURATION_XML
    )


def test_enrich_award_expiry_prefers_explicit_tender_end_date(
    tmp_path: Path,
) -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=ORIGINAL_TENDER_EXPLICIT_END_XML
            )
        )
    )
    client = TedSearchClient(
        http_client=http_client,
        notice_base_url="https://ted.europa.test",
    )

    award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert award_notice.inferred_expiry_date == date(2026, 6, 30)
    assert award_notice.expiry_anchor == ExpiryAnchor.EXPLICIT_END
    assert award_notice.expiry_confidence == ConfidenceLevel.HIGH


def test_enrich_award_expiry_abstains_when_duration_absent_even_with_end_date(
    tmp_path: Path,
) -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                content=ORIGINAL_TENDER_END_WITHOUT_DURATION_XML,
            )
        )
    )
    client = TedSearchClient(
        http_client=http_client,
        notice_base_url="https://ted.europa.test",
    )

    award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert award_notice.inferred_expiry_date is None
    assert award_notice.expiry_anchor is None
    assert award_notice.expiry_confidence is None


def test_enrich_award_expiry_abstains_when_renewals_or_options_present(
    tmp_path: Path,
) -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=ORIGINAL_TENDER_WITH_OPTIONS_XML
            )
        )
    )
    client = TedSearchClient(
        http_client=http_client,
        notice_base_url="https://ted.europa.test",
    )

    award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert award_notice.inferred_expiry_date is None
    assert award_notice.expiry_anchor is None
    assert award_notice.expiry_confidence is None
    assert award_notice.renewal_present
    assert award_notice.options_present


def test_enrich_award_expiry_abstains_on_missing_or_malformed_ref_notice(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    award_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<TED_EXPORT>
  <FORM_SECTION>
    <F03_2014>
      <AWARD_CONTRACT>
        <AWARDED_CONTRACT>
          <DATE_CONCLUSION_CONTRACT>2024-01-02</DATE_CONCLUSION_CONTRACT>
        </AWARDED_CONTRACT>
      </AWARD_CONTRACT>
      <COMPLEMENTARY_INFO>
        <REF_NOTICE><NO_DOC_OJS>not a TED reference</NO_DOC_OJS></REF_NOTICE>
      </COMPLEMENTARY_INFO>
    </F03_2014>
  </FORM_SECTION>
</TED_EXPORT>
"""

    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: (
                requests.append(request)
                or httpx.Response(500, content=b"should not be fetched")
            )
        )
    )
    client = TedSearchClient(http_client=http_client)

    award_notice = client.enrich_award_expiry_from_xml(
        award_xml,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert award_notice.referenced_tender_publication_number is None
    assert award_notice.inferred_expiry_date is None
    assert requests == []


def test_enrich_award_expiry_handles_day_duration(
    tmp_path: Path,
) -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=ORIGINAL_TENDER_DAY_DURATION_XML
            )
        )
    )
    client = TedSearchClient(
        http_client=http_client,
        notice_base_url="https://ted.europa.test",
    )

    award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert award_notice.inferred_expiry_date == date(2024, 2, 16)
    assert award_notice.expiry_anchor == ExpiryAnchor.CONCLUSION_PLUS_DURATION
    assert award_notice.expiry_confidence == ConfidenceLevel.LOW
    assert award_notice.duration_value == 45
    assert award_notice.duration_unit == "day"


def test_enrich_award_expiry_handles_real_months_shape_and_renewal_guard(
    tmp_path: Path,
) -> None:
    http_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                content=ORIGINAL_TENDER_WITH_MONTHS_AND_RENEWAL_XML,
            )
        )
    )
    client = TedSearchClient(
        http_client=http_client,
        notice_base_url="https://ted.europa.test",
    )

    award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML_WITH_COMPOSITE_AWARD_DATE,
        raw_root=tmp_path / "raw",
        manifest_path=tmp_path / "processed" / "manifest.jsonl",
        fetched_at=FETCHED_AT,
    )

    assert award_notice.referenced_tender_publication_number == "427057-2015"
    assert award_notice.date_conclusion_contract == date(2016, 3, 31)
    assert award_notice.duration_value == 48
    assert award_notice.duration_unit == "month"
    assert award_notice.renewal_present
    assert not award_notice.options_present
    assert award_notice.inferred_expiry_date is None
    assert award_notice.expiry_anchor is None
    assert award_notice.expiry_confidence is None


def test_enrich_award_expiry_reuses_original_tender_fetch_state_on_not_modified(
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
                content=ORIGINAL_TENDER_MONTH_DURATION_XML,
                headers={
                    "ETag": '"same-original-tender"',
                    "Last-Modified": "Wed, 14 Jan 2026 10:00:00 GMT",
                },
            )
        return httpx.Response(304)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = TedSearchClient(
        http_client=http_client,
        notice_base_url="https://ted.europa.test",
    )
    manifest_path = tmp_path / "processed" / "manifest.jsonl"

    first_award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML,
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=FETCHED_AT,
    )
    second_award_notice = client.enrich_award_expiry_from_xml(
        AWARD_XML,
        raw_root=tmp_path / "raw",
        manifest_path=manifest_path,
        fetched_at=datetime(2026, 1, 16, 8, 30, tzinfo=UTC),
    )

    assert requests[1].headers["If-None-Match"] == '"same-original-tender"'
    assert requests[1].headers["If-Modified-Since"] == ("Wed, 14 Jan 2026 10:00:00 GMT")
    assert first_award_notice.original_tender_fetch_state is not None
    assert second_award_notice.original_tender_fetch_state == (
        first_award_notice.original_tender_fetch_state
    )
    assert second_award_notice.inferred_expiry_date == date(2027, 1, 2)
    assert read_manifest_states(manifest_path) == [
        first_award_notice.original_tender_fetch_state
    ]
