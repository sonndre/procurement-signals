from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Sequence

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.signals.grounding import normalize_for_evidence_match
from app.signals.models import (
    CandidateSignal,
    ConfidenceLevel,
    ProcurementStage,
    SourceDocument,
    SourceType,
)

NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]

SUBJECT_SIMILARITY_THRESHOLD = 0.7
MIN_SHARED_SUBJECT_TOKENS = 2
CORROBORATED_OUTPUT_KEY = "corroborated_signals"
CANDIDATE_INPUT_KEY = "candidates"
GENERIC_SOURCE_TITLES = frozenset(
    {
        "candidate",
        "document",
        "source",
        "unknown",
        "unknown document",
        "untitled",
    }
)
SUBJECT_STOPWORDS = frozenset(
    {
        "anskaffelse",
        "anskaffelser",
        "anskaffes",
        "av",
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
        "planlegger",
        "skal",
        "som",
        "til",
    }
)


class CorroborationModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class CorroboratedEvidence(CorroborationModel):
    source: SourceDocument
    page_number: int | None = None
    document_sha256: str | None = None
    source_type: SourceType | None = None
    evidence_quote: NonEmptyString
    confidence: ConfidenceLevel | None = None
    timing_estimate: NonEmptyString | None = None
    timing_notes: NonEmptyString | None = None
    procurement_stage: ProcurementStage | None = None
    rationale: NonEmptyString | None = None


class CorroboratedSignal(CorroborationModel):
    buyer: NonEmptyString
    category: NonEmptyString | None = None
    evidence: tuple[CorroboratedEvidence, ...]
    corroboration_count: int = Field(ge=1)
    confidence: ConfidenceLevel | None = None
    representative_timing_estimate: NonEmptyString | None = None
    corroboration_notes: NonEmptyString | None = None


class SourceIdentity(CorroborationModel):
    key: NonEmptyString
    reliable: bool


def load_candidate_signal_file(path: Path | str) -> tuple[CandidateSignal, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("candidate signal file must contain a JSON object")

    raw_candidates = payload.get(CANDIDATE_INPUT_KEY)
    if not isinstance(raw_candidates, list):
        raise ValueError("candidate signal file must contain a candidates list")

    return tuple(
        CandidateSignal.model_validate(raw_candidate)
        for raw_candidate in raw_candidates
    )


def write_corroborated_output(
    signals: Sequence[CorroboratedSignal],
    output_path: Path | str,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        CORROBORATED_OUTPUT_KEY: [signal.model_dump(mode="json") for signal in signals]
    }
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def corroborate_candidate_signals(
    candidates: Sequence[CandidateSignal],
) -> list[CorroboratedSignal]:
    groups: list[list[CandidateSignal]] = []
    for candidate in candidates:
        validate_candidate_can_be_corroborated(candidate)
        matching_group = find_corroboration_group(candidate, groups)
        if matching_group is None:
            groups.append([candidate])
        else:
            matching_group.append(candidate)

    return [build_corroborated_signal(group) for group in groups]


def validate_candidate_can_be_corroborated(candidate: CandidateSignal) -> None:
    if candidate_buyer(candidate) is None:
        raise ValueError("candidate buyer is required for corroboration")
    if candidate.evidence_quote is None:
        raise ValueError("candidate evidence_quote is required for corroboration")


def find_corroboration_group(
    candidate: CandidateSignal,
    groups: list[list[CandidateSignal]],
) -> list[CandidateSignal] | None:
    for group in groups:
        if candidate_matches_group(candidate, group):
            return group
    return None


def candidate_matches_group(
    candidate: CandidateSignal,
    group: list[CandidateSignal],
) -> bool:
    return all(candidates_corroborate(candidate, grouped) for grouped in group)


def candidates_corroborate(
    left: CandidateSignal,
    right: CandidateSignal,
) -> bool:
    if candidate_buyer(left) != candidate_buyer(right):
        return False

    similarity = candidate_subject_similarity(left, right)
    if similarity < SUBJECT_SIMILARITY_THRESHOLD:
        return False

    return shared_subject_token_count(left, right) >= MIN_SHARED_SUBJECT_TOKENS


def candidate_subject_similarity(
    left: CandidateSignal,
    right: CandidateSignal,
) -> float:
    left_tokens = subject_tokens(left.evidence_quote)
    right_tokens = subject_tokens(right.evidence_quote)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))


def shared_subject_token_count(
    left: CandidateSignal,
    right: CandidateSignal,
) -> int:
    return len(
        subject_tokens(left.evidence_quote) & subject_tokens(right.evidence_quote)
    )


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


def build_corroborated_signal(
    group: list[CandidateSignal],
) -> CorroboratedSignal:
    representatives = representative_candidates_by_source(group)
    representative = select_representative(representatives)
    corroboration_count = distinct_reliable_source_count(representatives)
    base_confidence = representative.confidence
    confidence = corroborated_confidence(base_confidence, corroboration_count)
    return CorroboratedSignal(
        buyer=candidate_buyer(representative) or "",
        category=representative.category,
        evidence=tuple(
            corroborated_evidence(candidate) for candidate in representatives
        ),
        corroboration_count=corroboration_count,
        confidence=confidence,
        representative_timing_estimate=representative.timing_estimate,
        corroboration_notes=corroboration_notes(
            base_confidence, confidence, corroboration_count
        ),
    )


def representative_candidates_by_source(
    group: list[CandidateSignal],
) -> list[CandidateSignal]:
    candidates_by_identity: dict[str, CandidateSignal] = {}
    for candidate in group:
        identity = source_identity(candidate.source)
        existing_candidate = candidates_by_identity.get(identity.key)
        if existing_candidate is None:
            candidates_by_identity[identity.key] = candidate
        else:
            candidates_by_identity[identity.key] = select_representative(
                [existing_candidate, candidate]
            )
    return list(candidates_by_identity.values())


def distinct_reliable_source_count(
    candidates: list[CandidateSignal],
) -> int:
    # Mirrored files can have different URLs but identical contents.
    reliable_identities = {
        candidate.document_sha256 or source_identity(candidate.source).key
        for candidate in candidates
        if source_identity(candidate.source).reliable
    }
    if reliable_identities:
        return len(reliable_identities)
    return 1


def corroborated_evidence(candidate: CandidateSignal) -> CorroboratedEvidence:
    if candidate.evidence_quote is None:
        raise ValueError("candidate evidence_quote is required for corroboration")
    return CorroboratedEvidence(
        source=candidate.source,
        document_sha256=candidate.document_sha256,
        page_number=candidate.page_number,
        source_type=candidate.source_type,
        evidence_quote=candidate.evidence_quote,
        confidence=candidate.confidence,
        timing_estimate=candidate.timing_estimate,
        timing_notes=candidate.timing_notes,
        procurement_stage=candidate.procurement_stage,
        rationale=candidate.rationale,
    )


def select_representative(
    candidates: Sequence[CandidateSignal],
) -> CandidateSignal:
    return max(
        candidates,
        key=lambda candidate: (
            confidence_rank(candidate.confidence),
            len(candidate.evidence_quote or ""),
        ),
    )


def corroborated_confidence(
    confidence: ConfidenceLevel | None,
    corroboration_count: int,
) -> ConfidenceLevel | None:
    if corroboration_count < 2:
        return confidence
    return elevate_confidence_once(confidence)


def elevate_confidence_once(
    confidence: ConfidenceLevel | None,
) -> ConfidenceLevel | None:
    if confidence == ConfidenceLevel.LOW:
        return ConfidenceLevel.MEDIUM
    if confidence == ConfidenceLevel.MEDIUM:
        return ConfidenceLevel.HIGH
    return confidence


def corroboration_notes(
    base_confidence: ConfidenceLevel | None,
    final_confidence: ConfidenceLevel | None,
    corroboration_count: int,
) -> str | None:
    if corroboration_count < 2:
        return None
    if base_confidence == final_confidence:
        return (
            f"{corroboration_count} distinct source documents strongly overlap "
            "on buyer and procurement subject; confidence was already at maximum."
        )
    return (
        f"Confidence elevated from {base_confidence.value if base_confidence else 'unknown'} "
        f"to {final_confidence.value if final_confidence else 'unknown'} because "
        f"{corroboration_count} distinct source documents strongly overlap on buyer "
        "and procurement subject."
    )


def confidence_rank(confidence: ConfidenceLevel | None) -> int:
    if confidence == ConfidenceLevel.HIGH:
        return 3
    if confidence == ConfidenceLevel.MEDIUM:
        return 2
    if confidence == ConfidenceLevel.LOW:
        return 1
    return 0


def source_identity(source: SourceDocument) -> SourceIdentity:
    if source.source_url:
        return SourceIdentity(key=f"url:{source.source_url}", reliable=True)
    if source.source_file:
        return SourceIdentity(key=f"file:{source.source_file}", reliable=True)

    normalized_title = normalize_for_evidence_match(source.title)
    if normalized_title and normalized_title not in GENERIC_SOURCE_TITLES:
        return SourceIdentity(key=f"title:{normalized_title}", reliable=True)
    return SourceIdentity(
        key=f"unreliable-title:{normalized_title or 'unknown'}", reliable=False
    )


def candidate_buyer(candidate: CandidateSignal) -> str | None:
    return candidate.buyer or candidate.source.buyer


def load_candidates_from_files(
    paths: Sequence[Path | str],
) -> tuple[CandidateSignal, ...]:
    candidates: list[CandidateSignal] = []
    for path in paths:
        candidates.extend(load_candidate_signal_file(path))
    return tuple(candidates)


def corroborated_output_payload(
    signals: Sequence[CorroboratedSignal],
) -> dict[str, Any]:
    return {
        CORROBORATED_OUTPUT_KEY: [signal.model_dump(mode="json") for signal in signals]
    }
