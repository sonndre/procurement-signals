import pytest

from app.extraction.models import ExtractedDocument
from app.signals.models import (
    CandidateSignal,
    ConfidenceLevel,
    ProcurementStage,
    SourceType,
)
from app.signals.review import ReviewDecision, approve_candidate_signal, candidate_id
from tests.test_signal_models import make_source_document

SOURCE = make_source_document().model_copy(update={"buyer": "Example kommune"})
DOCUMENT = ExtractedDocument(
    source=SOURCE,
    pages=("", "Kommunen planlegger å anskaffe ny tilgangsstyring i 2028."),
    content_sha256="d" * 64,
)


def decision(candidate, action="approve"):
    return ReviewDecision(
        candidate_id=candidate_id(candidate), action=action, note="Test reason"
    )


def make_complete_candidate(**overrides: object) -> CandidateSignal:
    values = {
        "source": SOURCE,
        "document_sha256": DOCUMENT.content_sha256,
        "page_number": 2,
        "source_type": SourceType.STRATEGY_DOC,
        "buyer": "Example kommune",
        "category": "Cybersecurity",
        "evidence_quote": DOCUMENT.pages[1],
        "confidence": ConfidenceLevel.MEDIUM,
        "timing_estimate": "Possible activity within 6-18 months.",
        "timing_notes": "Timing is inferred from the planning document.",
        "procurement_stage": ProcurementStage.FUTURE_NEED,
        "suggested_action": "Monitor next committee meeting.",
        "uncertainty_notes": "Timing and procurement route are not yet clear.",
        "rationale": "The quote points to a possible IAM-related need.",
    }
    values.update(overrides)
    return CandidateSignal(**values)


def test_complete_candidate_can_be_approved() -> None:
    candidate = make_complete_candidate()

    approved_signal = approve_candidate_signal(candidate, DOCUMENT, decision(candidate))

    assert approved_signal.buyer == candidate.buyer
    assert approved_signal.category == candidate.category
    assert approved_signal.source == candidate.source
    assert approved_signal.source_type == candidate.source_type
    assert approved_signal.evidence_quote == candidate.evidence_quote
    assert approved_signal.confidence == candidate.confidence
    assert approved_signal.timing_estimate == candidate.timing_estimate
    assert approved_signal.timing_notes == candidate.timing_notes
    assert approved_signal.procurement_stage == candidate.procurement_stage
    assert approved_signal.suggested_action == candidate.suggested_action


def test_approval_creates_new_approved_signal() -> None:
    candidate = make_complete_candidate()

    approved_signal = approve_candidate_signal(candidate, DOCUMENT, decision(candidate))

    assert approved_signal is not candidate


@pytest.mark.parametrize(
    "field_name",
    [
        "buyer",
        "procurement_stage",
        "page_number",
        "document_sha256",
        "category",
        "evidence_quote",
        "confidence",
        "source_type",
        "timing_estimate",
        "timing_notes",
        "suggested_action",
        "uncertainty_notes",
        "rationale",
    ],
)
def test_incomplete_candidate_cannot_be_approved(field_name: str) -> None:
    candidate = make_complete_candidate(**{field_name: None})

    with pytest.raises(ValueError):
        approve_candidate_signal(candidate, DOCUMENT, decision(candidate))
