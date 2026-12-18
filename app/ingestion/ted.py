from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import httpx
from pydantic import BaseModel, ConfigDict

from app.ingestion.storage import (
    FetchState,
    build_conditional_headers,
    latest_fetch_state,
    response_is_not_modified,
    store_raw_document,
)
from app.signals.models import ConfidenceLevel, SourceType

DEFAULT_BASE_URL = "https://api.ted.europa.eu"
DEFAULT_NOTICE_BASE_URL = "https://ted.europa.eu"
DEFAULT_USER_AGENT = "procurement-signals/0.1"
TED_SOURCE_NAME = "ted"
TED_SEARCH_PATH = "/v3/notices/search"
DEFAULT_NORWAY_AWARD_QUERY = "buyer-country=NOR AND notice-type=can-standard"
DEFAULT_FIELDS = (
    "publication-number",
    "notice-title",
    "buyer-name",
    "buyer-country",
    "notice-type",
    "publication-date",
    "contract-conclusion-date",
    "contract-duration-period-lot",
    "contract-duration-start-date-lot",
    "contract-duration-end-date-lot",
    "links",
)
DEFAULT_SCOPE = "ALL"
DEFAULT_PAGINATION_MODE = "PAGE_NUMBER"
MAX_LIMIT = 250
MIN_LIMIT = 1
OJS_REFERENCE_PATTERN = re.compile(
    r"^\s*(?P<year>\d{4})\s*/\s*S\s+\d+\s*-\s*(?P<doc>\d+)\s*$"
)


class ExpiryAnchor(StrEnum):
    EXPLICIT_END = "explicit_end"
    START_PLUS_DURATION = "start_plus_duration"
    CONCLUSION_PLUS_DURATION = "conclusion_plus_duration"


class DurationUnit(StrEnum):
    DAY = "day"
    MONTH = "month"


class TedAwardNotice(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    date_conclusion_contract: date | None = None
    referenced_tender_publication_number: str | None = None
    original_tender_fetch_state: FetchState | None = None
    inferred_expiry_date: date | None = None
    expiry_anchor: ExpiryAnchor | None = None
    expiry_confidence: ConfidenceLevel | None = None
    duration_value: int | None = None
    duration_unit: DurationUnit | None = None
    renewal_present: bool = False
    options_present: bool = False


class TedXmlFetchResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    fetch_state: FetchState
    content: bytes
    not_modified: bool = False


class TenderDurationInfo(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    date_start: date | None = None
    date_end: date | None = None
    duration_value: int | None = None
    duration_unit: DurationUnit | None = None
    renewal_present: bool = False
    options_present: bool = False


class TedSearchResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    fetch_state: FetchState
    raw_payload: dict[str, Any] | None = None
    not_modified: bool = False


class TedSearchClient:
    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        base_url: str = DEFAULT_BASE_URL,
        notice_base_url: str = DEFAULT_NOTICE_BASE_URL,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self.http_client = http_client or httpx.Client(base_url=base_url)
        self.notice_base_url = notice_base_url.rstrip("/")
        self.user_agent = user_agent

    def search_norway_award_notices(
        self,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        query: str = DEFAULT_NORWAY_AWARD_QUERY,
        fields: tuple[str, ...] = DEFAULT_FIELDS,
        page: int = 1,
        limit: int = 25,
        scope: str = DEFAULT_SCOPE,
        fetched_at: datetime | None = None,
    ) -> TedSearchResult:
        return self.search_notices(
            raw_root=raw_root,
            manifest_path=manifest_path,
            query=query,
            fields=fields,
            page=page,
            limit=limit,
            scope=scope,
            source_type=SourceType.AWARD_NOTICE,
            fetched_at=fetched_at,
        )

    def search_notices(
        self,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        query: str,
        fields: tuple[str, ...],
        page: int = 1,
        limit: int = 25,
        scope: str = DEFAULT_SCOPE,
        source_type: SourceType = SourceType.TED_NOTICE,
        fetched_at: datetime | None = None,
    ) -> TedSearchResult:
        request_body = build_search_body(
            query=query,
            fields=fields,
            page=page,
            limit=limit,
            scope=scope,
        )
        request_content = encode_request_body(request_body)
        request_url = self.request_url()
        request_identity = request_identity_url(request_url, request_content)
        previous_state = latest_fetch_state(manifest_path, request_identity)
        request = self.http_client.build_request(
            "POST",
            TED_SEARCH_PATH,
            content=request_content,
            headers=self.build_headers(previous_state),
        )

        response = self.http_client.send(request)
        if response_is_not_modified(response.status_code):
            if previous_state is None:
                raise ValueError("received 304 without a previous fetch state")
            return TedSearchResult(fetch_state=previous_state, not_modified=True)

        response.raise_for_status()
        fetch_state = store_raw_document(
            raw_root,
            manifest_path,
            source_name=TED_SOURCE_NAME,
            source_url=request_identity,
            source_type=source_type,
            content=response.content,
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
            fetched_at=fetched_at,
            suffix=".json",
        )
        return TedSearchResult(
            fetch_state=fetch_state,
            raw_payload=response.json(),
        )

    def build_headers(self, previous_state: FetchState | None) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
            **build_conditional_headers(previous_state),
        }

    def request_url(self) -> str:
        return str(self.http_client.build_request("POST", TED_SEARCH_PATH).url)

    def enrich_award_expiry_from_xml(
        self,
        award_xml: bytes,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        fetched_at: datetime | None = None,
    ) -> TedAwardNotice:
        award_root = parse_xml(award_xml)
        conclusion_date = find_first_date(
            award_root,
            "DATE_CONCLUSION_CONTRACT",
        ) or find_composite_date(award_root, "CONTRACT_AWARD_DATE")
        referenced_tender_publication_number = publication_number_from_ojs_reference(
            find_ref_notice_ojs_reference(award_root)
        )
        if referenced_tender_publication_number is None:
            return TedAwardNotice(date_conclusion_contract=conclusion_date)

        original_tender_fetch = self.fetch_notice_xml(
            referenced_tender_publication_number,
            raw_root=raw_root,
            manifest_path=manifest_path,
            fetched_at=fetched_at,
        )
        tender_info = parse_tender_duration_info(original_tender_fetch.content)
        expiry_date, expiry_anchor, expiry_confidence = infer_expiry(
            tender_info,
            conclusion_date,
        )
        return TedAwardNotice(
            date_conclusion_contract=conclusion_date,
            referenced_tender_publication_number=referenced_tender_publication_number,
            original_tender_fetch_state=original_tender_fetch.fetch_state,
            inferred_expiry_date=expiry_date,
            expiry_anchor=expiry_anchor,
            expiry_confidence=expiry_confidence,
            duration_value=tender_info.duration_value,
            duration_unit=tender_info.duration_unit,
            renewal_present=tender_info.renewal_present,
            options_present=tender_info.options_present,
        )

    def fetch_notice_xml(
        self,
        publication_number: str,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        fetched_at: datetime | None = None,
    ) -> TedXmlFetchResult:
        source_url = f"{self.notice_base_url}/en/notice/{publication_number}/xml"
        previous_state = latest_fetch_state(manifest_path, source_url)
        request = self.http_client.build_request(
            "GET",
            source_url,
            headers=self.build_xml_headers(previous_state),
        )
        response = self.http_client.send(request)
        if response_is_not_modified(response.status_code):
            if previous_state is None:
                raise ValueError("received 304 without a previous fetch state")
            return TedXmlFetchResult(
                fetch_state=previous_state,
                content=Path(previous_state.raw_path).read_bytes(),
                not_modified=True,
            )

        response.raise_for_status()
        fetch_state = store_raw_document(
            raw_root,
            manifest_path,
            source_name=TED_SOURCE_NAME,
            source_url=source_url,
            source_type=SourceType.OTHER,
            content=response.content,
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
            fetched_at=fetched_at,
            suffix=".xml",
        )
        return TedXmlFetchResult(fetch_state=fetch_state, content=response.content)

    def build_xml_headers(self, previous_state: FetchState | None) -> dict[str, str]:
        return {
            "Accept": "application/xml, text/xml, */*",
            "User-Agent": self.user_agent,
            **build_conditional_headers(previous_state),
        }


def build_search_body(
    *,
    query: str,
    fields: tuple[str, ...],
    page: int,
    limit: int,
    scope: str,
) -> dict[str, Any]:
    if not query.strip():
        raise ValueError("query is required")
    if not fields:
        raise ValueError("at least one TED field is required")
    if page < 1:
        raise ValueError("page must be greater than or equal to 1")
    if limit < MIN_LIMIT or limit > MAX_LIMIT:
        raise ValueError("limit must be between 1 and 250")

    return {
        "query": query,
        "fields": list(fields),
        "page": page,
        "limit": limit,
        "scope": scope,
        "paginationMode": DEFAULT_PAGINATION_MODE,
    }


def encode_request_body(request_body: dict[str, Any]) -> bytes:
    return json.dumps(
        request_body,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def request_identity_url(request_url: str, request_content: bytes) -> str:
    separator = "&" if "?" in request_url else "?"
    request_sha256 = sha256(request_content).hexdigest()
    return f"{request_url}{separator}request_sha256={request_sha256}"


def publication_number_from_ojs_reference(reference: str | None) -> str | None:
    if reference is None:
        return None
    match = OJS_REFERENCE_PATTERN.fullmatch(reference)
    if match is None:
        return None
    return f"{match.group('doc')}-{match.group('year')}"


def find_ref_notice_ojs_reference(root: ElementTree.Element) -> str | None:
    ref_notice = find_first_element(root, "REF_NOTICE")
    if ref_notice is None:
        return None
    return find_first_text(ref_notice, "NO_DOC_OJS")


def notice_xml_url(notice_base_url: str, publication_number: str) -> str:
    return f"{notice_base_url.rstrip('/')}/en/notice/{publication_number}/xml"


def parse_tender_duration_info(tender_xml: bytes) -> TenderDurationInfo:
    root = parse_xml(tender_xml)
    duration_value, duration_unit = find_duration(root)

    return TenderDurationInfo(
        date_start=find_first_date(root, "DATE_START"),
        date_end=find_first_date(root, "DATE_END"),
        duration_value=duration_value,
        duration_unit=duration_unit,
        renewal_present=not has_element(root, "NO_RENEWAL")
        or has_any_element(root, ("RENEWAL", "RENEWALS", "RECURRENT_CONTRACT")),
        options_present=not has_element(root, "NO_OPTIONS")
        or has_any_element(root, ("OPTIONS", "OPTIONS_DESCR")),
    )


def find_duration(root: ElementTree.Element) -> tuple[int | None, DurationUnit | None]:
    duration_element = find_first_element(root, "DURATION")
    if duration_element is not None and duration_element.text:
        return normalize_duration(
            integer_value(duration_element.text),
            duration_element.get("TYPE"),
        )

    months_text = find_first_text(root, "MONTHS")
    if months_text is not None:
        return normalize_duration(integer_value(months_text), "MONTH")

    days_text = find_first_text(root, "DAYS")
    if days_text is not None:
        return normalize_duration(integer_value(days_text), "DAY")

    return None, None


def infer_expiry(
    tender_info: TenderDurationInfo,
    conclusion_date: date | None,
) -> tuple[date | None, ExpiryAnchor | None, ConfidenceLevel | None]:
    if tender_info.renewal_present or tender_info.options_present:
        return None, None, None
    if tender_info.duration_value is None or tender_info.duration_unit is None:
        return None, None, None
    if tender_info.date_end is not None:
        return tender_info.date_end, ExpiryAnchor.EXPLICIT_END, ConfidenceLevel.HIGH
    if tender_info.date_start is not None:
        return (
            add_duration(
                tender_info.date_start,
                tender_info.duration_value,
                tender_info.duration_unit,
            ),
            ExpiryAnchor.START_PLUS_DURATION,
            ConfidenceLevel.MEDIUM,
        )
    if conclusion_date is not None:
        return (
            add_duration(
                conclusion_date,
                tender_info.duration_value,
                tender_info.duration_unit,
            ),
            ExpiryAnchor.CONCLUSION_PLUS_DURATION,
            ConfidenceLevel.LOW,
        )
    return None, None, None


def add_duration(anchor_date: date, value: int, unit: DurationUnit) -> date:
    if unit == DurationUnit.DAY:
        return anchor_date + timedelta(days=value)
    return add_months(anchor_date, value)


def add_months(anchor_date: date, months: int) -> date:
    month_index = anchor_date.month - 1 + months
    year = anchor_date.year + month_index // 12
    month = month_index % 12 + 1
    day = min(anchor_date.day, days_in_month(year, month))
    return date(year, month, day)


def days_in_month(year: int, month: int) -> int:
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    return (next_month - timedelta(days=1)).day


def duration_unit_from_type(unit_type: str | None) -> DurationUnit | None:
    if unit_type is None:
        return None
    normalized_unit_type = unit_type.strip().upper()
    if normalized_unit_type == "DAY":
        return DurationUnit.DAY
    if normalized_unit_type == "MONTH":
        return DurationUnit.MONTH
    if normalized_unit_type == "YEAR":
        return DurationUnit.MONTH
    return None


def normalize_duration(
    raw_duration_value: int | None,
    unit_type: str | None,
) -> tuple[int | None, DurationUnit | None]:
    if raw_duration_value is None:
        return None, None
    duration_unit = duration_unit_from_type(unit_type)
    if duration_unit is None:
        return None, None
    if unit_type and unit_type.strip().upper() == "YEAR":
        return raw_duration_value * 12, DurationUnit.MONTH
    return raw_duration_value, duration_unit


def integer_value(value: str) -> int | None:
    stripped_value = value.strip()
    if not stripped_value.isdigit():
        return None
    return int(stripped_value)


def parse_xml(xml_content: bytes) -> ElementTree.Element:
    return ElementTree.fromstring(xml_content)


def find_first_text(root: ElementTree.Element, tag_name: str) -> str | None:
    element = find_first_element(root, tag_name)
    if element is None or element.text is None:
        return None
    stripped_text = element.text.strip()
    return stripped_text or None


def find_first_date(root: ElementTree.Element, tag_name: str) -> date | None:
    text = find_first_text(root, tag_name)
    if text is None:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def find_composite_date(root: ElementTree.Element, tag_name: str) -> date | None:
    element = find_first_element(root, tag_name)
    if element is None:
        return None
    day = find_first_text(element, "DAY")
    month = find_first_text(element, "MONTH")
    year = find_first_text(element, "YEAR")
    if day is None or month is None or year is None:
        return None
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


def find_first_element(
    root: ElementTree.Element,
    tag_name: str,
) -> ElementTree.Element | None:
    for element in root.iter():
        if local_name(element.tag) == tag_name:
            return element
    return None


def has_element(root: ElementTree.Element, tag_name: str) -> bool:
    return find_first_element(root, tag_name) is not None


def has_any_element(root: ElementTree.Element, tag_names: tuple[str, ...]) -> bool:
    return any(has_element(root, tag_name) for tag_name in tag_names)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]
