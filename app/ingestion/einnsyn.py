from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
from pydantic import BaseModel, ConfigDict, StringConstraints

from app.ingestion.storage import (
    FetchState,
    build_conditional_headers,
    latest_fetch_state,
    response_is_not_modified,
    store_raw_document,
)
from app.signals.models import SourceType

NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]

DEFAULT_BASE_URL = "https://api.einnsyn.no"
DEFAULT_USER_AGENT = "procurement-signals/0.1"
EINNSYN_SOURCE_NAME = "einnsyn"
JOURNALPOST_ENTITY = "Journalpost"
DEFAULT_SEARCH_EXPAND = "administrativEnhetObjekt"
MAX_LIMIT = 100
MIN_LIMIT = 1


class EInnsynLead(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    source_name: NonEmptyString = EINNSYN_SOURCE_NAME
    source_url: NonEmptyString
    source_type: SourceType = SourceType.POSTJOURNAL
    external_id: NonEmptyString
    title: NonEmptyString
    buyer: NonEmptyString | None = None
    published_at: datetime | None = None
    raw_fetch_state: FetchState


class EInnsynSearchResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    fetch_state: FetchState
    leads: tuple[EInnsynLead, ...]
    not_modified: bool = False


class EInnsynClient:
    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self.http_client = http_client or httpx.Client(base_url=base_url)
        self.api_key = api_key
        self.user_agent = user_agent

    def search_journalposts(
        self,
        query: str,
        *,
        raw_root: Path | str,
        manifest_path: Path | str,
        limit: int = 25,
        starting_after: str | None = None,
        fetched_at: datetime | None = None,
        expand: str | None = DEFAULT_SEARCH_EXPAND,
    ) -> EInnsynSearchResult:
        if not query.strip():
            raise ValueError("query is required")
        if limit < MIN_LIMIT or limit > MAX_LIMIT:
            raise ValueError("limit must be between 1 and 100")

        params = build_search_params(
            query=query,
            limit=limit,
            starting_after=starting_after,
            expand=expand,
        )
        request_url = str(self.request_url(params))
        previous_state = latest_fetch_state(manifest_path, request_url)
        request = self.http_client.build_request(
            "GET",
            "/search",
            params=params,
            headers=self.build_headers(previous_state),
        )

        response = self.http_client.send(request)
        if response_is_not_modified(response.status_code):
            if previous_state is None:
                raise ValueError("received 304 without a previous fetch state")
            return EInnsynSearchResult(
                fetch_state=previous_state,
                leads=(),
                not_modified=True,
            )

        response.raise_for_status()
        fetch_state = store_raw_document(
            raw_root,
            manifest_path,
            source_name=EINNSYN_SOURCE_NAME,
            source_url=request_url,
            source_type=SourceType.POSTJOURNAL,
            content=response.content,
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
            fetched_at=fetched_at,
            suffix=".json",
        )
        payload = response.json()
        items = extract_items(payload)
        leads = tuple(
            lead
            for item in items
            if isinstance(item, dict)
            if (lead := lead_from_item(item, fetch_state, self.http_client.base_url))
            is not None
        )
        return EInnsynSearchResult(fetch_state=fetch_state, leads=leads)

    def build_headers(self, previous_state: FetchState | None) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": self.user_agent,
            **build_conditional_headers(previous_state),
        }
        if self.api_key:
            headers["API-KEY"] = self.api_key
        return headers

    def request_url(self, params: dict[str, str]) -> httpx.URL:
        return self.http_client.build_request("GET", "/search", params=params).url


def build_search_params(
    *,
    query: str,
    limit: int,
    starting_after: str | None = None,
    expand: str | None = None,
) -> dict[str, str]:
    params = {
        "query": query,
        "entity": JOURNALPOST_ENTITY,
        "limit": str(limit),
    }
    if starting_after:
        params["startingAfter"] = starting_after
    if expand:
        params["expand"] = expand
    return params


def extract_items(payload: Any) -> list[Any]:
    if not isinstance(payload, dict):
        raise ValueError("eInnsyn response must be a JSON object")
    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("eInnsyn response items must be a list")
    return items


def lead_from_item(
    item: dict[str, Any],
    fetch_state: FetchState,
    base_url: httpx.URL,
) -> EInnsynLead | None:
    external_id = string_value(item.get("id"))
    if external_id is None:
        return None

    title = (
        string_value(item.get("offentligTittel"))
        or string_value(item.get("title"))
        or external_id
    )
    return EInnsynLead(
        source_url=str(base_url.join(f"/journalpost/{external_id}")),
        external_id=external_id,
        title=title,
        buyer=buyer_from_item(item),
        published_at=datetime_value(item.get("publisertDato")),
        raw_fetch_state=fetch_state,
    )


def buyer_from_item(item: dict[str, Any]) -> str | None:
    administrative_unit = item.get("administrativEnhetObjekt")
    if isinstance(administrative_unit, dict):
        return string_value(administrative_unit.get("navn"))
    return None


def string_value(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def datetime_value(value: Any) -> datetime | None:
    text_value = string_value(value)
    if text_value is None:
        return None
    return datetime.fromisoformat(text_value.replace("Z", "+00:00"))
