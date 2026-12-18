from datetime import date

import pytest
from pydantic import ValidationError

from app.signals.models import (
    ApprovedSignal,
    CandidateSignal,
    ConfidenceLevel,
    ReportItem,
    SourceDocument,
    SourceType,
)


def make_source_document() -> SourceDocument:
    return SourceDocument(
        title="Digitaliseringsstrategi 2026",
        source_type=SourceType.STRATEGY_DOC,
        source_url="https://example.test/document",
        document_date=date(2026, 1, 15),
    )


def make_approved_signal(**overrides: object) -> ApprovedSignal:
    values = {
        "page_number": 1,
        "document_sha256": "a" * 64,
        "procurement_stage": "future_need",
        "review_note": "Confirm the scope at the next committee meeting.",
        "buyer": "Example kommune",
        "category": "Cybersecurity",
        "source": make_source_document(),
        "source_type": SourceType.STRATEGY_DOC,
        "evidence_quote": "Kommunen skal styrke identitets- og tilgangsstyring.",
        "confidence": ConfidenceLevel.MEDIUM,
        "timing_estimate": "Possible activity within 6-18 months.",
        "timing_notes": "Timing is inferred from the planning document.",
        "suggested_action": "Monitor next committee meeting.",
        "uncertainty_notes": "Timing and procurement route are not yet clear.",
        "rationale": "The quote points to a possible IAM-related need.",
    }
    values.update(overrides)
    return ApprovedSignal(**values)


def make_report_item(**overrides: object) -> ReportItem:
    approved_signal = make_approved_signal()
    values = {
        "title": "Possible IAM modernization need",
        "buyer": approved_signal.buyer,
        "category": approved_signal.category,
        "likely_need": "Identity and access management improvements.",
        "evidence": approved_signal.evidence_quote,
        "why_it_matters": "IAM suppliers may want to monitor planning documents.",
        "timing_estimate": "Possible activity within 6-18 months.",
        "timing_notes": approved_signal.timing_notes,
        "confidence": approved_signal.confidence,
        "suggested_action": approved_signal.suggested_action,
        "source": approved_signal.source,
    }
    values.update(overrides)
    return ReportItem(**values)


def test_source_document_accepts_url_reference() -> None:
    source = SourceDocument(
        title="Budget",
        source_type=SourceType.BUDGET,
        source_url="https://example.test/budget",
    )

    assert source.source_url == "https://example.test/budget"


def test_source_document_accepts_file_reference() -> None:
    source = SourceDocument(
        title="Meeting minutes",
        source_type=SourceType.MEETING_MINUTES,
        buyer="Eidsvoll kommune",
        source_file="data/raw/minutes.pdf",
    )

    assert source.source_file == "data/raw/minutes.pdf"
    assert source.buyer == "Eidsvoll kommune"


def test_source_document_rejects_missing_source_reference() -> None:
    with pytest.raises(ValidationError):
        SourceDocument(title="Missing reference")


def test_candidate_signal_can_be_incomplete_before_review() -> None:
    candidate = CandidateSignal(
        source=make_source_document(),
        evidence_quote="Kommunen vurderer bedre sikkerhetsløsninger.",
    )

    assert candidate.buyer is None
    assert candidate.evidence_quote == "Kommunen vurderer bedre sikkerhetsløsninger."
    assert candidate.merged_from == 1


@pytest.mark.parametrize(
    "field_name",
    [
        "buyer",
        "category",
        "evidence_quote",
        "page_number",
        "document_sha256",
        "review_note",
        "procurement_stage",
        "confidence",
        "source_type",
        "timing_estimate",
        "timing_notes",
        "suggested_action",
    ],
)
def test_approved_signal_rejects_missing_required_fields(field_name: str) -> None:
    with pytest.raises(ValidationError):
        make_approved_signal(**{field_name: None})


def test_approved_signal_rejects_missing_source_reference() -> None:
    with pytest.raises(ValidationError):
        make_approved_signal(source=None)


@pytest.mark.parametrize(
    "field_name",
    [
        "buyer",
        "category",
        "evidence",
        "confidence",
        "timing_estimate",
        "suggested_action",
        "source",
    ],
)
def test_report_item_rejects_missing_reportable_fields(field_name: str) -> None:
    with pytest.raises(ValidationError):
        make_report_item(**{field_name: None})


def test_report_item_accepts_complete_reportable_signal() -> None:
    report_item = make_report_item()

    assert report_item.buyer == "Example kommune"
    assert report_item.confidence == ConfidenceLevel.MEDIUM


def test_models_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        make_approved_signal(unexpected="value")
