"""Keep review decisions tied to the exact candidate the reviewer saw."""

from datetime import datetime, timezone
from hashlib import sha256
from typing import Literal

from pydantic import Field, model_validator

from app.extraction.models import ExtractedDocument
from app.signals.grounding import EvidenceGroundingError
from app.signals.models import (
    ApprovedSignal,
    CandidateSignal,
    ProcurementSignalModel,
    ProcurementStage,
    ReportItem,
    SourceType,
)
from app.signals.offline import disqualifying_reason, passages


def candidate_id(candidate: CandidateSignal) -> str:
    return sha256(candidate.model_dump_json().encode("utf-8")).hexdigest()


class ReviewDecision(ProcurementSignalModel):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: Literal["approve", "reject", "skip", "blocked"]
    note: str = ""
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def require_reason(self) -> "ReviewDecision":
        if self.action != "skip" and not self.note:
            raise ValueError("A decision requires a reason")
        return self


def verify_candidate(candidate: CandidateSignal, document: ExtractedDocument) -> None:
    """Only the locally opened document supplies evidence, never a path in a response."""
    if (
        candidate.source != document.source
        or candidate.document_sha256 != document.content_sha256
    ):
        raise EvidenceGroundingError("Source metadata or file digest does not match")
    if candidate.buyer != document.source.buyer or not candidate.buyer:
        raise ValueError("Buyer must match the supplied document buyer")
    if (
        candidate.source_type != document.source.source_type
        or candidate.source_type
        in {SourceType.AWARD_NOTICE, SourceType.DOFFIN_NOTICE, SourceType.TED_NOTICE}
    ):
        raise ValueError("Inconsistent source type or published notice")
    number = candidate.page_number
    if number is None or not 1 <= number <= len(document.pages):
        raise EvidenceGroundingError("Missing or invalid page number")
    page = document.pages[number - 1]
    quote = candidate.evidence_quote
    if not quote or quote not in page:
        raise EvidenceGroundingError("Quote is not verbatim on the cited page")
    if len(quote.split()) < 5:
        raise EvidenceGroundingError("Quote is too short to review")
    if candidate.procurement_stage not in {
        ProcurementStage.FUTURE_NEED,
        ProcurementStage.BUDGETED,
    }:
        raise ValueError("Only proposed future needs or budgeted plans are eligible")
    # A fragment can remove negation, change 25 to 5 or turn Nabokommunen
    # into kommunen. Require the whole passage even for imported model results.
    if quote not in passages(page):
        raise EvidenceGroundingError("Use one complete sentence from the page")
    if page.count(quote) != 1:
        raise EvidenceGroundingError("Quote occurs more than once on this page")
    if reason := disqualifying_reason(quote):
        raise ValueError(reason)
    missing = [
        field
        for field in ApprovedSignal.model_fields
        if field != "review_note" and getattr(candidate, field) is None
    ]
    if missing:
        raise ValueError("Incomplete candidate: " + ", ".join(missing))


def approve_candidate_signal(
    candidate: CandidateSignal,
    document: ExtractedDocument,
    decision: ReviewDecision,
) -> ApprovedSignal:
    if decision.action != "approve" or decision.candidate_id != candidate_id(candidate):
        raise ValueError("Explicit approval of this exact candidate is required")
    verify_candidate(candidate, document)
    return ApprovedSignal(
        **candidate.model_dump(exclude={"merged_from"}), review_note=decision.note
    )


def to_report_item(signal: ApprovedSignal) -> ReportItem:
    return ReportItem(
        title=f"Monitor {signal.buyer}",
        buyer=signal.buyer,
        category=signal.category,
        likely_need=signal.rationale,
        evidence=signal.evidence_quote,
        why_it_matters=signal.review_note,
        timing_estimate=signal.timing_estimate,
        timing_notes=signal.timing_notes,
        confidence=signal.confidence,
        suggested_action=signal.suggested_action,
        uncertainty_notes=signal.uncertainty_notes,
        source=signal.source,
        page_number=signal.page_number,
        document_sha256=signal.document_sha256,
    )
