from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ingestion import (
    FetchState,
    build_conditional_headers,
    content_matches_state,
    latest_fetch_state,
    raw_document_path,
    read_manifest_states,
    response_is_not_modified,
    store_raw_document,
)
from app.signals.models import SourceType

FETCHED_AT = datetime(2026, 1, 15, 8, 30, tzinfo=UTC)


def test_raw_document_path_is_deterministic_and_safe() -> None:
    source_url = "https://example.test/docs/Budsjett 2026.pdf?download=1"
    content_sha256 = "a" * 64

    first_path = raw_document_path(
        Path("data/raw"),
        source_name="eInnsyn API",
        source_url=source_url,
        content_sha256=content_sha256,
    )
    second_path = raw_document_path(
        Path("data/raw"),
        source_name="eInnsyn API",
        source_url=source_url,
        content_sha256=content_sha256,
    )

    assert first_path == second_path
    assert first_path.parent.parent == Path("data/raw/einnsyn-api")
    assert first_path.name == f"{content_sha256}.pdf"


def test_fetch_state_is_frozen_and_rejects_extra_fields() -> None:
    state = FetchState(
        source_name="einnsyn",
        source_url="https://example.test/documents/1",
        source_type=SourceType.POSTJOURNAL,
        raw_path="data/raw/einnsyn/path/document.pdf",
        content_sha256="b" * 64,
        fetched_at=FETCHED_AT,
    )

    with pytest.raises(ValidationError):
        FetchState.model_validate({**state.model_dump(), "unexpected": "value"})

    with pytest.raises(ValidationError):
        state.content_sha256 = "c" * 64  # type: ignore[misc]


def test_fetch_state_requires_timezone_aware_fetch_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        FetchState(
            source_name="ted",
            source_url="https://example.test/notices/1",
            source_type=SourceType.AWARD_NOTICE,
            raw_path="data/raw/ted/path/notice.json",
            content_sha256="c" * 64,
            fetched_at=datetime(2026, 1, 15, 8, 30),
        )


def test_store_raw_document_writes_raw_bytes_and_manifest(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    manifest_path = tmp_path / "processed" / "raw_manifest.jsonl"
    content = b"Dette er et offentlig dokument."

    state = store_raw_document(
        raw_root,
        manifest_path,
        source_name="einnsyn",
        source_url="https://example.test/docs/1.pdf",
        source_type=SourceType.POSTJOURNAL,
        content=content,
        etag='"abc123"',
        last_modified="Mon, 12 Jan 2026 10:00:00 GMT",
        fetched_at=FETCHED_AT,
    )

    assert Path(state.raw_path).read_bytes() == content
    assert state.content_sha256 == (
        "ee1129d79bbbf3aa12149566c04bef05dcf94104865f813ea99b452ee293b952"
    )
    assert state.etag == '"abc123"'
    assert state.last_modified == "Mon, 12 Jan 2026 10:00:00 GMT"
    assert read_manifest_states(manifest_path) == [state]


def test_store_raw_document_does_not_reappend_identical_state(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    manifest_path = tmp_path / "processed" / "raw_manifest.jsonl"
    kwargs = {
        "source_name": "ted",
        "source_url": "https://example.test/notices/1.json",
        "source_type": SourceType.AWARD_NOTICE,
        "content": b'{"notice": "award"}',
        "etag": '"same"',
        "last_modified": "Tue, 13 Jan 2026 10:00:00 GMT",
        "fetched_at": FETCHED_AT,
    }

    first_state = store_raw_document(raw_root, manifest_path, **kwargs)
    second_state = store_raw_document(
        raw_root,
        manifest_path,
        **{**kwargs, "fetched_at": datetime(2026, 1, 16, 8, 30, tzinfo=UTC)},
    )

    assert second_state == first_state
    assert read_manifest_states(manifest_path) == [first_state]


def test_store_raw_document_appends_changed_content(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    manifest_path = tmp_path / "processed" / "raw_manifest.jsonl"

    first_state = store_raw_document(
        raw_root,
        manifest_path,
        source_name="ted",
        source_url="https://example.test/notices/1.json",
        source_type=SourceType.AWARD_NOTICE,
        content=b'{"notice": "award"}',
        fetched_at=FETCHED_AT,
    )
    second_state = store_raw_document(
        raw_root,
        manifest_path,
        source_name="ted",
        source_url="https://example.test/notices/1.json",
        source_type=SourceType.AWARD_NOTICE,
        content=b'{"notice": "updated award"}',
        fetched_at=datetime(2026, 1, 16, 8, 30, tzinfo=UTC),
    )

    states = read_manifest_states(manifest_path)
    assert states == [first_state, second_state]
    assert first_state.content_sha256 != second_state.content_sha256
    assert latest_fetch_state(manifest_path, "https://example.test/notices/1.json") == (
        second_state
    )


def test_conditional_request_headers_use_etag_and_last_modified() -> None:
    state = FetchState(
        source_name="einnsyn",
        source_url="https://example.test/documents/1",
        source_type=SourceType.POSTJOURNAL,
        raw_path="data/raw/einnsyn/path/document.pdf",
        content_sha256="d" * 64,
        fetched_at=FETCHED_AT,
        etag='"abc123"',
        last_modified="Mon, 12 Jan 2026 10:00:00 GMT",
    )

    assert build_conditional_headers(state) == {
        "If-None-Match": '"abc123"',
        "If-Modified-Since": "Mon, 12 Jan 2026 10:00:00 GMT",
    }


def test_content_and_response_idempotency_helpers() -> None:
    state = FetchState(
        source_name="einnsyn",
        source_url="https://example.test/documents/1",
        source_type=SourceType.POSTJOURNAL,
        raw_path="data/raw/einnsyn/path/document.pdf",
        content_sha256=(
            "ee1129d79bbbf3aa12149566c04bef05dcf94104865f813ea99b452ee293b952"
        ),
        fetched_at=FETCHED_AT,
    )

    assert content_matches_state(b"Dette er et offentlig dokument.", state)
    assert not content_matches_state(b"Endret dokument.", state)
    assert response_is_not_modified(304)
    assert not response_is_not_modified(200)
