from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class ConfidenceLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ProcurementStage(StrEnum):
    FUTURE_NEED = "future_need"
    BUDGETED = "budgeted"
    ACTIVE_PROCUREMENT = "active_procurement"
    AWARDED = "awarded"
    ROUTINE_RENEWAL = "routine_renewal"
    ASPIRATIONAL = "aspirational"
    OPERATIONAL = "operational"


class SourceType(StrEnum):
    TED_NOTICE = "ted_notice"
    DOFFIN_NOTICE = "doffin_notice"
    AWARD_NOTICE = "award_notice"
    BUDGET = "budget"
    ECONOMIC_PLAN = "economic_plan"
    MEETING_MINUTES = "meeting_minutes"
    POLITICAL_CASE = "political_case"
    STRATEGY_DOC = "strategy_doc"
    POSTJOURNAL = "postjournal"
    MUNICIPALITY_WEB = "municipality_web"
    OTHER = "other"


class ProcurementSignalModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class SourceDocument(ProcurementSignalModel):
    title: NonEmptyString
    source_type: SourceType = SourceType.OTHER
    buyer: NonEmptyString | None = None
    source_url: NonEmptyString | None = None
    source_file: NonEmptyString | None = None
    document_date: date | None = None

    @model_validator(mode="after")
    def require_source_reference(self) -> SourceDocument:
        if self.source_url is None and self.source_file is None:
            raise ValueError("source_url or source_file is required")
        return self


class EvidenceLocation(ProcurementSignalModel):
    page_number: int | None = Field(default=None, ge=1, strict=True)
    document_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class CandidateSignal(EvidenceLocation):
    source: SourceDocument
    source_type: SourceType | None = None
    buyer: NonEmptyString | None = None
    category: NonEmptyString | None = None
    evidence_quote: NonEmptyString | None = None
    confidence: ConfidenceLevel | None = None
    timing_estimate: NonEmptyString | None = None
    timing_notes: NonEmptyString | None = None
    procurement_stage: ProcurementStage | None = None
    suggested_action: NonEmptyString | None = None
    uncertainty_notes: NonEmptyString | None = None
    rationale: NonEmptyString | None = None
    merged_from: int = Field(default=1, ge=1)


class ApprovedSignal(EvidenceLocation):
    page_number: int = Field(ge=1, strict=True)
    document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    review_note: NonEmptyString
    buyer: NonEmptyString
    category: NonEmptyString
    source: SourceDocument
    source_type: SourceType
    evidence_quote: NonEmptyString
    confidence: ConfidenceLevel
    timing_estimate: NonEmptyString
    timing_notes: NonEmptyString
    procurement_stage: Literal[ProcurementStage.FUTURE_NEED, ProcurementStage.BUDGETED]
    suggested_action: NonEmptyString
    uncertainty_notes: NonEmptyString
    rationale: NonEmptyString


class ReportItem(EvidenceLocation):
    title: NonEmptyString
    buyer: NonEmptyString
    category: NonEmptyString
    likely_need: NonEmptyString
    evidence: NonEmptyString
    why_it_matters: NonEmptyString
    timing_estimate: NonEmptyString
    timing_notes: NonEmptyString | None = None
    confidence: ConfidenceLevel
    suggested_action: NonEmptyString
    source: SourceDocument
    uncertainty_notes: NonEmptyString | None = None
