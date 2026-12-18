from __future__ import annotations

import json
import re
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict

from app.ingestion.storage import FetchState
from app.ingestion.ted import TedSearchClient, TedSearchResult
from app.signals.models import CandidateSignal, SourceType

CROSS_REFERENCE_FIELDS = (
    "publication-number",
    "notice-title",
    "buyer-name",
    "buyer-country",
    "notice-type",
    "publication-date",
)
MATCH_STATUS_MESSAGES = {
    "match_found": "matching published notice found",
    "no_published_notice_found": "no published notice found",
    "no_confident_match": "no confident match",
}
GENERIC_MATCH_TOKENS = frozenset(
    {
        "anskaffelse",
        "anskaffelser",
        "avtale",
        "kommune",
        "kommunen",
        "kommunal",
        "digital",
        "digitalisering",
        "for",
        "innkjop",
        "innkjøp",
        "kjop",
        "kjøp",
        "kontrakt",
        "losning",
        "løsning",
        "ny",
        "nye",
        "nytt",
        "og",
        "rammeavtale",
        "system",
        "tjeneste",
        "tjenester",
    }
)
STRONG_SINGLE_MATCH_TOKENS = frozenset(
    {
        "aksesspunkt",
        "aksesspunkter",
        "azure",
        "brannmur",
        "driftsavtale",
        "edr",
        "firewall",
        "iam",
        "mdm",
        "microsoft",
        "palo",
        "pam",
        "soc",
        "tilgangsstyring",
        "uem",
    }
)


class TedCrossReferenceStatus(StrEnum):
    MATCH_FOUND = "match_found"
    NO_PUBLISHED_NOTICE_FOUND = "no_published_notice_found"
    NO_CONFIDENT_MATCH = "no_confident_match"


class TedPublishedNotice(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    publication_number: str
    title: str | None = None
    buyer: str | None = None
    publication_date: date | None = None


class TedCrossReferenceResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    status: TedCrossReferenceStatus
    match_found: bool
    message: str
    fetch_state: FetchState
    notice: TedPublishedNotice | None = None


def cross_reference_candidate_notice(
    candidate: CandidateSignal,
    *,
    key_terms: Sequence[str] | None = None,
    client: TedSearchClient,
    raw_root: Path | str,
    manifest_path: Path | str,
    publication_date_from: date | None = None,
    publication_date_to: date | None = None,
    limit: int = 25,
    fetched_at: datetime | None = None,
) -> TedCrossReferenceResult:
    """Query one page of TED with the buyer and category or explicit search terms."""
    buyer = candidate.buyer or candidate.source.buyer
    if buyer is None:
        raise ValueError("candidate buyer is required for TED cross-reference")

    terms = normalized_key_terms(
        key_terms if key_terms is not None else candidate_default_key_terms(candidate)
    )
    if not terms:
        raise ValueError("at least one cross-reference key term is required")

    search_result = client.search_notices(
        raw_root=raw_root,
        manifest_path=manifest_path,
        query=build_cross_reference_query(buyer, terms),
        fields=CROSS_REFERENCE_FIELDS,
        limit=limit,
        source_type=SourceType.TED_NOTICE,
        fetched_at=fetched_at,
    )
    payload = search_payload(search_result)
    notices = [
        notice
        for notice in parse_published_notices(payload)
        if notice_in_date_window(
            notice,
            publication_date_from=publication_date_from,
            publication_date_to=publication_date_to,
        )
    ]
    if not notices:
        return ted_cross_reference_result(
            TedCrossReferenceStatus.NO_PUBLISHED_NOTICE_FOUND,
            search_result.fetch_state,
        )

    for notice in notices:
        if notice_confidently_matches(buyer, terms, notice):
            return ted_cross_reference_result(
                TedCrossReferenceStatus.MATCH_FOUND,
                search_result.fetch_state,
                notice=notice,
            )

    return ted_cross_reference_result(
        TedCrossReferenceStatus.NO_CONFIDENT_MATCH,
        search_result.fetch_state,
    )


def ted_cross_reference_result(
    status: TedCrossReferenceStatus,
    fetch_state: FetchState,
    *,
    notice: TedPublishedNotice | None = None,
) -> TedCrossReferenceResult:
    return TedCrossReferenceResult(
        status=status,
        match_found=status == TedCrossReferenceStatus.MATCH_FOUND,
        message=MATCH_STATUS_MESSAGES[status.value],
        fetch_state=fetch_state,
        notice=notice,
    )


def build_cross_reference_query(buyer: str, key_terms: Sequence[str]) -> str:
    buyer_clause = fuzzy_ted_field_clause("buyer-name", buyer)
    term_clause = " OR ".join(
        fuzzy_ted_field_clause("notice-title", term) for term in key_terms
    )
    return f"buyer-country=NOR AND {buyer_clause} AND ({term_clause})"


def fuzzy_ted_field_clause(field_name: str, term: str) -> str:
    return f"{field_name}~{quote_ted_query_term(term)}"


def quote_ted_query_term(term: str) -> str:
    escaped_term = term.replace('"', r"\"")
    return f'"{escaped_term}"'


def normalized_key_terms(key_terms: Sequence[str]) -> tuple[str, ...]:
    return tuple(term for term in (key_term.strip() for key_term in key_terms) if term)


def candidate_default_key_terms(candidate: CandidateSignal) -> tuple[str, ...]:
    # Keep free-text evidence, rationale and analyst recommendations local.
    return (candidate.category,) if candidate.category else ()


def search_payload(search_result: TedSearchResult) -> dict[str, Any]:
    if search_result.raw_payload is not None:
        return search_result.raw_payload
    return json.loads(
        Path(search_result.fetch_state.raw_path).read_text(encoding="utf-8")
    )


def parse_published_notices(payload: dict[str, Any]) -> list[TedPublishedNotice]:
    raw_notices = payload.get("notices", [])
    if not isinstance(raw_notices, list):
        return []

    notices = []
    for raw_notice in raw_notices:
        if isinstance(raw_notice, dict):
            publication_number = first_text(raw_notice.get("publication-number"))
            if publication_number is not None:
                notices.append(
                    TedPublishedNotice(
                        publication_number=publication_number,
                        title=first_text(raw_notice.get("notice-title")),
                        buyer=first_text(raw_notice.get("buyer-name")),
                        publication_date=parse_ted_publication_date(
                            raw_notice.get("publication-date")
                        ),
                    )
                )
    return notices


def notice_in_date_window(
    notice: TedPublishedNotice,
    *,
    publication_date_from: date | None,
    publication_date_to: date | None,
) -> bool:
    if publication_date_from is None and publication_date_to is None:
        return True
    if notice.publication_date is None:
        return False
    if (
        publication_date_from is not None
        and notice.publication_date < publication_date_from
    ):
        return False
    if (
        publication_date_to is not None
        and notice.publication_date > publication_date_to
    ):
        return False
    return True


def notice_confidently_matches(
    buyer: str,
    key_terms: Sequence[str],
    notice: TedPublishedNotice,
) -> bool:
    if not buyer_confidently_matches(buyer, notice.buyer):
        return False
    notice_text = " ".join(text for text in (notice.title, notice.buyer) if text)
    return key_terms_confidently_match(key_terms, notice_text)


def buyer_confidently_matches(candidate_buyer: str, notice_buyer: str | None) -> bool:
    if notice_buyer is None:
        return False
    candidate_tokens = significant_tokens(candidate_buyer)
    notice_tokens = significant_tokens(notice_buyer)
    if candidate_tokens and candidate_tokens.issubset(notice_tokens):
        return True
    return normalize_for_match(candidate_buyer) in normalize_for_match(notice_buyer)


def key_terms_confidently_match(key_terms: Sequence[str], notice_text: str) -> bool:
    notice_tokens = significant_tokens(notice_text)
    key_tokens = significant_tokens(" ".join(key_terms))
    overlap = key_tokens.intersection(notice_tokens)
    if len(overlap) >= 2:
        return True
    if len(overlap) == 1:
        token = next(iter(overlap))
        return token in STRONG_SINGLE_MATCH_TOKENS
    return any(
        exact_phrase_matches(key_term, notice_text)
        for key_term in key_terms
        if len(significant_tokens(key_term)) >= 2
    )


def exact_phrase_matches(phrase: str, text: str) -> bool:
    return normalize_for_match(phrase) in normalize_for_match(text)


def significant_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[\wæøåÆØÅ]+", text.casefold())
        if len(token) >= 3 and token not in GENERIC_MATCH_TOKENS
    }


def normalize_for_match(text: str) -> str:
    return " ".join(re.findall(r"[\wæøåÆØÅ]+", text.casefold()))


def parse_ted_publication_date(value: Any) -> date | None:
    text = first_text(value)
    if text is None:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def first_text(value: Any) -> str | None:
    if isinstance(value, str):
        stripped_value = value.strip()
        return stripped_value or None
    if isinstance(value, list):
        for item in value:
            text = first_text(item)
            if text is not None:
                return text
        return None
    if isinstance(value, dict):
        for language in ("nor", "nob", "nno", "eng", "mul"):
            text = first_text(value.get(language))
            if text is not None:
                return text
        for item in value.values():
            text = first_text(item)
            if text is not None:
                return text
    return None
