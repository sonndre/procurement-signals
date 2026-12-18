from __future__ import annotations

import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

from app.signals.models import SourceType

NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
Sha256Hex = Annotated[
    str,
    StringConstraints(pattern=r"^[a-f0-9]{64}$", strip_whitespace=True),
]

DEFAULT_RAW_SUFFIX = ".bin"
NOT_MODIFIED_STATUS = 304
SAFE_SUFFIX_PATTERN = re.compile(r"^\.[a-z0-9][a-z0-9._-]{0,31}$")
SLUG_PATTERN = re.compile(r"[^a-z0-9._-]+")


class FetchState(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    source_name: NonEmptyString
    source_url: NonEmptyString
    source_type: SourceType = SourceType.OTHER
    raw_path: NonEmptyString
    content_sha256: Sha256Hex
    fetched_at: datetime
    etag: NonEmptyString | None = None
    last_modified: NonEmptyString | None = None

    @field_validator("fetched_at")
    @classmethod
    def require_timezone_aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("fetched_at must be timezone-aware")
        return value


def store_raw_document(
    raw_root: Path | str,
    manifest_path: Path | str,
    *,
    source_name: str,
    source_url: str,
    source_type: SourceType = SourceType.OTHER,
    content: bytes,
    etag: str | None = None,
    last_modified: str | None = None,
    fetched_at: datetime | None = None,
    suffix: str | None = None,
) -> FetchState:
    if not content:
        raise ValueError("raw content is empty")

    content_sha256 = compute_sha256(content)
    raw_path = raw_document_path(
        raw_root,
        source_name=source_name,
        source_url=source_url,
        content_sha256=content_sha256,
        suffix=suffix,
    )
    state = FetchState(
        source_name=source_name,
        source_url=source_url,
        source_type=source_type,
        raw_path=str(raw_path),
        content_sha256=content_sha256,
        fetched_at=fetched_at or datetime.now(UTC),
        etag=etag,
        last_modified=last_modified,
    )

    existing_state = latest_fetch_state(manifest_path, source_url)
    if existing_state and states_refer_to_same_stored_version(existing_state, state):
        return existing_state

    write_raw_bytes(raw_path, content)
    append_manifest_state(manifest_path, state)
    return state


def raw_document_path(
    raw_root: Path | str,
    *,
    source_name: str,
    source_url: str,
    content_sha256: str,
    suffix: str | None = None,
) -> Path:
    validate_sha256(content_sha256)
    source_slug = slugify_source_name(source_name)
    url_hash = sha256(source_url.encode("utf-8")).hexdigest()[:16]
    resolved_suffix = normalize_suffix(suffix or suffix_from_url(source_url))
    return (
        Path(raw_root) / source_slug / url_hash / f"{content_sha256}{resolved_suffix}"
    )


def read_manifest_states(manifest_path: Path | str) -> list[FetchState]:
    path = Path(manifest_path)
    if not path.exists():
        return []

    states = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            states.append(FetchState.model_validate_json(line))
    return states


def build_conditional_headers(state: FetchState | None) -> dict[str, str]:
    if state is None:
        return {}

    headers = {}
    if state.etag:
        headers["If-None-Match"] = state.etag
    if state.last_modified:
        headers["If-Modified-Since"] = state.last_modified
    return headers


def content_matches_state(content: bytes, state: FetchState | None) -> bool:
    if state is None:
        return False
    return compute_sha256(content) == state.content_sha256


def response_is_not_modified(status_code: int) -> bool:
    return status_code == NOT_MODIFIED_STATUS


def latest_fetch_state(
    manifest_path: Path | str,
    source_url: str,
) -> FetchState | None:
    matching_states = [
        state
        for state in read_manifest_states(manifest_path)
        if state.source_url == source_url
    ]
    if not matching_states:
        return None
    return matching_states[-1]


def append_manifest_state(manifest_path: Path | str, state: FetchState) -> None:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as manifest_file:
        manifest_file.write(f"{state.model_dump_json()}\n")


def write_raw_bytes(raw_path: Path, content: bytes) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists() and raw_path.read_bytes() != content:
        raise ValueError("raw path already exists with different content")
    raw_path.write_bytes(content)


def compute_sha256(content: bytes) -> str:
    return sha256(content).hexdigest()


def states_refer_to_same_stored_version(
    existing_state: FetchState,
    new_state: FetchState,
) -> bool:
    return (
        existing_state.source_name == new_state.source_name
        and existing_state.source_url == new_state.source_url
        and existing_state.source_type == new_state.source_type
        and existing_state.raw_path == new_state.raw_path
        and existing_state.content_sha256 == new_state.content_sha256
        and existing_state.etag == new_state.etag
        and existing_state.last_modified == new_state.last_modified
    )


def slugify_source_name(source_name: str) -> str:
    slug = SLUG_PATTERN.sub("-", source_name.strip().lower()).strip("-._")
    if not slug:
        raise ValueError("source_name must contain at least one safe character")
    return slug


def suffix_from_url(source_url: str) -> str:
    suffix = Path(urlsplit(source_url).path).suffix.lower()
    return suffix or DEFAULT_RAW_SUFFIX


def normalize_suffix(suffix: str) -> str:
    normalized_suffix = suffix.strip().lower()
    if not normalized_suffix:
        return DEFAULT_RAW_SUFFIX
    if not normalized_suffix.startswith("."):
        normalized_suffix = f".{normalized_suffix}"
    if not SAFE_SUFFIX_PATTERN.fullmatch(normalized_suffix):
        return DEFAULT_RAW_SUFFIX
    return normalized_suffix


def validate_sha256(content_sha256: str) -> None:
    if not re.fullmatch(r"^[a-f0-9]{64}$", content_sha256):
        raise ValueError("content_sha256 must be a 64-character lowercase hex digest")
