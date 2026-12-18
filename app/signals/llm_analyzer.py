from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.extraction.models import TextChunk
from app.signals.grounding import (
    EvidenceGroundingError,
    normalize_for_evidence_match,
    require_grounded_candidate_signal,
)
from app.signals.models import CandidateSignal, ConfidenceLevel, SourceDocument

PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "prompts/candidate_signal_extraction.md"
)
EVIDENCE_SUBJECT_SIMILARITY_THRESHOLD = 0.6
TIMING_DISAGREEMENT_NOTE_PREFIX = "Other passes inferred:"
SUBJECT_STOPWORDS = frozenset(
    {
        "anskaffelse",
        "anskaffes",
        "budsjett",
        "budsjettet",
        "det",
        "for",
        "fra",
        "gjennomfores",
        "i",
        "inn",
        "kommune",
        "kommunen",
        "lagt",
        "med",
        "midler",
        "ny",
        "nye",
        "nytt",
        "og",
        "om",
        "pa",
        "skal",
        "som",
        "til",
    }
)


def analyze_chunks(
    chunks: Sequence[TextChunk], *, client: Any
) -> list[CandidateSignal]:
    candidates: list[CandidateSignal] = []
    for chunk in chunks:
        response_text = call_llm_client(client, build_prompt(chunk))
        rejected = 0
        for candidate in parse_candidate_response(response_text, source=chunk.source):
            try:
                grounded_candidate = require_grounded_candidate_signal(
                    candidate, chunk.text
                )
            except EvidenceGroundingError:
                rejected += 1
                continue
            candidates.append(attach_chunk_metadata(grounded_candidate, chunk))
        if rejected:
            print(
                json.dumps(
                    {
                        "warning": "ungrounded_evidence",
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "rejected": rejected,
                    }
                ),
                file=sys.stderr,
            )
    return deduplicate_candidate_signals(candidates)


def build_prompt(chunk: TextChunk) -> str:
    """The user message contains only data. Keep files, URLs and titles local."""
    return json.dumps(
        {
            "source": chunk.source.model_dump(
                mode="json", include={"buyer", "document_date", "source_type"}
            ),
            "page_number": chunk.page_number,
            "passage": chunk.text,
        },
        ensure_ascii=False,
    )


def call_llm_client(client: Any, prompt: str) -> str:
    if callable(client):
        return str(client(prompt))
    if hasattr(client, "complete"):
        return str(client.complete(prompt))
    raise TypeError("client must be callable or expose complete(prompt)")


def parse_candidate_response(
    response_text: str,
    *,
    source: SourceDocument,
) -> tuple[CandidateSignal, ...]:
    raw_response = parse_response_json(response_text)
    raw_candidates = (
        raw_response.get("candidates")
        if isinstance(raw_response, dict)
        else raw_response
    )
    if not isinstance(raw_candidates, list):
        raise ValueError("model response must contain a candidates array")
    return tuple(
        CandidateSignal.model_validate(
            normalize_raw_candidate(raw_candidate, source=source)
        )
        for raw_candidate in raw_candidates
    )


def parse_response_json(response_text: str) -> Any:
    stripped_response = strip_json_code_fence(response_text)
    try:
        return json.loads(stripped_response)
    except json.JSONDecodeError as error:
        embedded_json = extract_embedded_json_text(stripped_response)
        if embedded_json is None:
            raise error
        return json.loads(embedded_json)


def extract_embedded_json_text(response_text: str) -> str | None:
    for start_index, opener in iter_json_starts(response_text):
        closer = "}" if opener == "{" else "]"
        end_index = response_text.rfind(closer)
        if end_index <= start_index:
            continue
        candidate_json = response_text[start_index : end_index + 1]
        try:
            json.loads(candidate_json)
        except json.JSONDecodeError:
            continue
        return candidate_json
    return None


def iter_json_starts(response_text: str) -> tuple[tuple[int, str], ...]:
    return tuple(
        (index, character)
        for index, character in enumerate(response_text)
        if character in {"{", "["}
    )


def normalize_raw_candidate(raw_candidate: Any, *, source: SourceDocument) -> dict:
    if not isinstance(raw_candidate, dict):
        raise ValueError("each candidate must be an object")

    normalized = dict(raw_candidate)
    move_field(normalized, from_key="interpretation", to_key="rationale")
    move_field(normalized, from_key="description", to_key="rationale")
    move_field(normalized, from_key="timeframe", to_key="timing_estimate")

    for field in ("page_number", "document_sha256", "merged_from"):
        normalized.pop(field, None)
    normalized["source"] = source
    normalized["source_type"] = source.source_type
    if source.buyer is not None:
        normalized["buyer"] = source.buyer

    return {
        key: value
        for key, value in normalized.items()
        if key in CandidateSignal.model_fields
    }


def move_field(candidate: dict, *, from_key: str, to_key: str) -> None:
    if from_key not in candidate:
        return
    if candidate.get(to_key) is None:
        candidate[to_key] = candidate[from_key]
    del candidate[from_key]


def attach_chunk_metadata(
    candidate: CandidateSignal,
    chunk: TextChunk,
) -> CandidateSignal:
    if chunk.source.buyer is None and buyer_missing_from_chunk(
        candidate.buyer, chunk.text
    ):
        print(
            f"WARNING: proposed buyer absent from page {chunk.page_number}, verify manually.",
            file=sys.stderr,
        )
    return candidate.model_copy(
        update={
            "page_number": chunk.page_number,
            "document_sha256": chunk.document_sha256,
        }
    )


def buyer_missing_from_chunk(buyer: str | None, chunk_text: str) -> bool:
    if buyer is None:
        return False
    normalized_buyer = normalize_for_evidence_match(buyer)
    normalized_text = normalize_for_evidence_match(chunk_text)
    return normalized_buyer not in normalized_text


def deduplicate_candidate_signals(
    candidates: list[CandidateSignal],
) -> list[CandidateSignal]:
    groups: list[list[CandidateSignal]] = []
    for candidate in candidates:
        matching_group = find_duplicate_group(candidate, groups)
        if matching_group is None:
            groups.append([candidate])
        else:
            matching_group.append(candidate)
    return [merge_duplicate_group(group) for group in groups]


def find_duplicate_group(
    candidate: CandidateSignal,
    groups: list[list[CandidateSignal]],
) -> list[CandidateSignal] | None:
    for group in groups:
        if any(
            candidates_are_duplicates(candidate, grouped_candidate)
            for grouped_candidate in group
        ):
            return group
    return None


def candidates_are_duplicates(
    left: CandidateSignal,
    right: CandidateSignal,
) -> bool:
    # Repeated statements on another page or in another file are separate evidence.
    if (
        left.source != right.source
        or left.document_sha256 != right.document_sha256
        or left.page_number != right.page_number
        or left.procurement_stage != right.procurement_stage
    ):
        return False
    if left.buyer is None or right.buyer is None:
        return False
    if left.buyer != right.buyer:
        return False
    if not categories_match(left.category, right.category):
        return False
    return (
        evidence_subject_similarity(left.evidence_quote, right.evidence_quote)
        >= EVIDENCE_SUBJECT_SIMILARITY_THRESHOLD
    )


def categories_match(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return False
    return normalize_for_evidence_match(left) == normalize_for_evidence_match(right)


def evidence_subject_similarity(left: str | None, right: str | None) -> float:
    left_tokens = subject_tokens(left)
    right_tokens = subject_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    shared_tokens = left_tokens & right_tokens
    return len(shared_tokens) / min(len(left_tokens), len(right_tokens))


def subject_tokens(text: str | None) -> set[str]:
    if text is None:
        return set()
    return {
        token
        for token in normalize_for_evidence_match(text).split()
        if token not in SUBJECT_STOPWORDS and not token_is_timing_noise(token)
    }


def token_is_timing_noise(token: str) -> bool:
    return token.isdigit() and len(token) == 4


def merge_duplicate_group(group: list[CandidateSignal]) -> CandidateSignal:
    representative = select_representative(group)
    return representative.model_copy(
        update={
            "merged_from": sum(candidate.merged_from for candidate in group),
            "timing_notes": merge_timing_notes(representative, group),
        }
    )


def select_representative(group: list[CandidateSignal]) -> CandidateSignal:
    return max(
        group,
        key=lambda candidate: (
            confidence_rank(candidate.confidence),
            len(candidate.evidence_quote or ""),
        ),
    )


def confidence_rank(confidence: ConfidenceLevel | None) -> int:
    if confidence == ConfidenceLevel.HIGH:
        return 3
    if confidence == ConfidenceLevel.MEDIUM:
        return 2
    if confidence == ConfidenceLevel.LOW:
        return 1
    return 0


def merge_timing_notes(
    representative: CandidateSignal,
    group: list[CandidateSignal],
) -> str | None:
    other_timings = distinct_other_timings(representative.timing_estimate, group)
    if not other_timings:
        return representative.timing_notes

    disagreement_note = (
        f"{TIMING_DISAGREEMENT_NOTE_PREFIX} {', '.join(other_timings)} "
        "- verify against source."
    )
    if representative.timing_notes is None:
        return disagreement_note
    return f"{representative.timing_notes} {disagreement_note}"


def distinct_other_timings(
    selected_timing: str | None,
    group: list[CandidateSignal],
) -> list[str]:
    other_timings: list[str] = []
    for candidate in group:
        timing = candidate.timing_estimate
        if timing is None or timing == selected_timing or timing in other_timings:
            continue
        other_timings.append(timing)
    return other_timings


def strip_json_code_fence(response_text: str) -> str:
    stripped = response_text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()
