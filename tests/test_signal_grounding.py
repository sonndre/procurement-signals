import pytest

from app.signals.grounding import (
    EvidenceGroundingError,
    evidence_quote_is_grounded,
    locate_grounded_evidence_span,
    require_grounded_candidate_signal,
)
from app.signals.models import CandidateSignal, ConfidenceLevel, SourceType
from app.signals.review import approve_candidate_signal
from tests.test_signal_models import make_source_document
from tests.test_signal_review import DOCUMENT, decision, make_complete_candidate

SOURCE_TEXT = """
Kommunen skal styrke identitets- og tilgangsstyring.
Tiltaket omtales i økonomiplanen.
"""


def make_candidate(**overrides: object) -> CandidateSignal:
    values = {
        "source": make_source_document(),
        "source_type": SourceType.STRATEGY_DOC,
        "buyer": "Example kommune",
        "category": "Cybersecurity",
        "evidence_quote": "Kommunen skal styrke identitets- og tilgangsstyring.",
        "confidence": ConfidenceLevel.MEDIUM,
        "timing_estimate": "Possible activity within 6-18 months.",
        "timing_notes": "Timing is inferred from the planning document.",
        "suggested_action": "Monitor next committee meeting.",
        "uncertainty_notes": "Timing and procurement route are not yet clear.",
        "rationale": "The quote points to a possible IAM-related need.",
    }
    values.update(overrides)
    return CandidateSignal(**values)


def test_evidence_quote_is_grounded_with_exact_match() -> None:
    assert evidence_quote_is_grounded(
        "Kommunen skal styrke identitets- og tilgangsstyring.",
        SOURCE_TEXT,
    )


def test_locate_grounded_evidence_span_returns_exact_source_span() -> None:
    grounded_span = locate_grounded_evidence_span(
        "Kommunen skal styrke identitets- og tilgangsstyring.",
        SOURCE_TEXT,
    )

    assert grounded_span == "Kommunen skal styrke identitets- og tilgangsstyring."


def test_evidence_quote_is_grounded_with_whitespace_and_punctuation_variance() -> None:
    assert evidence_quote_is_grounded(
        "kommunen skal styrke identitets og tilgangsstyring",
        SOURCE_TEXT,
    )


def test_locate_grounded_evidence_span_returns_source_span_for_normalized_match() -> (
    None
):
    grounded_span = locate_grounded_evidence_span(
        "kommunen skal styrke identitets og tilgangsstyring",
        SOURCE_TEXT,
    )

    assert grounded_span == "Kommunen skal styrke identitets- og tilgangsstyring."


def test_locate_grounded_evidence_span_fuzzy_matches_typo_quote() -> None:
    grounded_span = locate_grounded_evidence_span(
        "Kommunen skall styrke identitets- og tilgansstyring",
        SOURCE_TEXT,
    )

    assert grounded_span == "Kommunen skal styrke identitets- og tilgangsstyring."


def test_evidence_quote_is_not_grounded_when_quote_is_missing() -> None:
    assert not evidence_quote_is_grounded(
        "Kommunen skal kjøpe nytt sakssystem.",
        SOURCE_TEXT,
    )


def test_locate_grounded_evidence_span_returns_none_for_unrelated_quote() -> None:
    assert (
        locate_grounded_evidence_span(
            "Kommunen skal kjøpe nytt sakssystem.",
            SOURCE_TEXT,
        )
        is None
    )


@pytest.mark.parametrize("evidence_quote", ["", "   ", None])
def test_evidence_quote_is_not_grounded_when_quote_is_empty(
    evidence_quote: str | None,
) -> None:
    assert not evidence_quote_is_grounded(evidence_quote, SOURCE_TEXT)


def test_require_grounded_candidate_signal_returns_candidate_when_grounded() -> None:
    candidate = make_candidate()

    grounded_candidate = require_grounded_candidate_signal(candidate, SOURCE_TEXT)

    assert grounded_candidate == candidate


def test_require_grounded_candidate_signal_rejects_missing_candidate_quote() -> None:
    candidate = make_candidate(evidence_quote=None)

    with pytest.raises(EvidenceGroundingError, match="evidence_quote is required"):
        require_grounded_candidate_signal(candidate, SOURCE_TEXT)


def test_require_grounded_candidate_signal_rejects_ungrounded_quote() -> None:
    candidate = make_candidate(evidence_quote="Kommunen skal kjøpe nytt sakssystem.")

    with pytest.raises(EvidenceGroundingError, match="not found in source text"):
        require_grounded_candidate_signal(candidate, SOURCE_TEXT)


def test_approve_grounded_candidate_signal_rejects_ungrounded_candidate() -> None:
    candidate = make_complete_candidate(
        evidence_quote="Kommunen skal kjøpe nytt sakssystem."
    )

    with pytest.raises(EvidenceGroundingError):
        approve_candidate_signal(candidate, DOCUMENT, decision(candidate))


def test_approve_grounded_candidate_signal_preserves_approval_validation() -> None:
    candidate = make_complete_candidate()

    approved_signal = approve_candidate_signal(candidate, DOCUMENT, decision(candidate))

    assert approved_signal.evidence_quote == candidate.evidence_quote
