import json
from pathlib import Path

import pytest

from app.signals.corroboration import (
    CORROBORATED_OUTPUT_KEY,
    CorroboratedSignal,
    corroborate_candidate_signals,
    load_candidate_signal_file,
    source_identity,
    write_corroborated_output,
)
from app.signals.models import (
    CandidateSignal,
    ConfidenceLevel,
    ProcurementStage,
    SourceDocument,
    SourceType,
)


def test_same_buyer_same_subject_across_distinct_documents_corroborates() -> None:
    first_quote = "Nytt IAM-system skal anskaffes for kommunen."
    second_quote = "Nytt IAM-system skal anskaffes i 2026."
    candidates = [
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote=first_quote,
            source_file="budget.md",
            confidence=ConfidenceLevel.MEDIUM,
        ),
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote=second_quote,
            source_file="meeting.md",
            confidence=ConfidenceLevel.MEDIUM,
        ),
    ]

    signals = corroborate_candidate_signals(candidates)

    assert len(signals) == 1
    signal = signals[0]
    assert signal.buyer == "Eidsvoll kommune"
    assert signal.corroboration_count == 2
    assert signal.confidence == ConfidenceLevel.HIGH
    assert len(signal.evidence) == 2
    assert [evidence.evidence_quote for evidence in signal.evidence] == [
        first_quote,
        second_quote,
    ]
    assert [evidence.source.source_file for evidence in signal.evidence] == [
        "budget.md",
        "meeting.md",
    ]
    assert signal.corroboration_notes is not None
    assert "2 distinct source documents" in signal.corroboration_notes


def test_same_buyer_different_subject_does_not_corroborate() -> None:
    candidates = [
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote="Nytt IAM-system skal anskaffes for kommunen.",
            source_file="budget.md",
        ),
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote="Nye servere i datasenteret skal anskaffes.",
            source_file="meeting.md",
            category="server modernisation",
        ),
    ]

    signals = corroborate_candidate_signals(candidates)

    assert len(signals) == 2
    assert {signal.corroboration_count for signal in signals} == {1}


def test_different_buyer_same_subject_does_not_corroborate() -> None:
    candidates = [
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote="Nytt IAM-system skal anskaffes for kommunen.",
            source_file="eidsvoll.md",
        ),
        candidate_signal(
            buyer="Fauske kommune",
            evidence_quote="Nytt IAM-system skal anskaffes i 2026.",
            source_file="fauske.md",
        ),
    ]

    signals = corroborate_candidate_signals(candidates)

    assert len(signals) == 2
    assert {signal.buyer for signal in signals} == {
        "Eidsvoll kommune",
        "Fauske kommune",
    }


def test_single_source_passes_through_with_unchanged_confidence() -> None:
    candidate = candidate_signal(
        buyer="Eidsvoll kommune",
        evidence_quote="Nytt IAM-system skal anskaffes for kommunen.",
        source_file="budget.md",
        confidence=ConfidenceLevel.LOW,
    )

    signals = corroborate_candidate_signals([candidate])

    assert len(signals) == 1
    assert signals[0].corroboration_count == 1
    assert signals[0].confidence == ConfidenceLevel.LOW
    assert signals[0].corroboration_notes is None
    assert signals[0].evidence[0].evidence_quote == candidate.evidence_quote


def test_multiple_candidates_from_same_document_count_as_one_source() -> None:
    first_quote = "Nytt IAM-system skal anskaffes for kommunen."
    second_quote = "Nytt IAM-system skal anskaffes i 2026."
    candidates = [
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote=first_quote,
            source_file="budget.md",
            confidence=ConfidenceLevel.LOW,
        ),
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote=second_quote,
            source_file="budget.md",
            confidence=ConfidenceLevel.HIGH,
        ),
    ]

    signals = corroborate_candidate_signals(candidates)

    assert len(signals) == 1
    assert signals[0].corroboration_count == 1
    assert signals[0].confidence == ConfidenceLevel.HIGH
    assert len(signals[0].evidence) == 1
    assert signals[0].evidence[0].evidence_quote == second_quote


def test_confidence_elevates_only_for_genuine_distinct_source_corroboration() -> None:
    weakly_related = [
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote="Nytt IAM-system skal anskaffes for kommunen.",
            source_file="budget.md",
            confidence=ConfidenceLevel.LOW,
        ),
        candidate_signal(
            buyer="Eidsvoll kommune",
            evidence_quote="IAM nevnes som et generelt tema.",
            source_file="strategy.md",
            confidence=ConfidenceLevel.LOW,
        ),
    ]
    strongly_related = [
        candidate_signal(
            buyer="Fauske kommune",
            evidence_quote="Nytt IAM-system skal anskaffes for kommunen.",
            source_file="budget.md",
            confidence=ConfidenceLevel.LOW,
        ),
        candidate_signal(
            buyer="Fauske kommune",
            evidence_quote="Nytt IAM-system skal anskaffes i 2026.",
            source_file="meeting.md",
            confidence=ConfidenceLevel.LOW,
        ),
    ]

    weak_signals = corroborate_candidate_signals(weakly_related)
    strong_signals = corroborate_candidate_signals(strongly_related)

    assert len(weak_signals) == 2
    assert all(signal.confidence == ConfidenceLevel.LOW for signal in weak_signals)
    assert len(strong_signals) == 1
    assert strong_signals[0].confidence == ConfidenceLevel.MEDIUM


def test_generic_title_only_source_identity_is_unreliable() -> None:
    source = SourceDocument.model_construct(
        title="Document",
        source_type=SourceType.BUDGET,
        buyer="Eidsvoll kommune",
        source_url=None,
        source_file=None,
        document_date=None,
    )

    identity = source_identity(source)

    assert identity.reliable is False


def test_evidence_quotes_are_never_altered_or_merged() -> None:
    first_quote = "Nytt IAM-system skal anskaffes for kommunen."
    second_quote = "Nytt IAM-system skal anskaffes i 2026."

    signal = corroborate_candidate_signals(
        [
            candidate_signal(
                buyer="Eidsvoll kommune",
                evidence_quote=first_quote,
                source_file="budget.md",
            ),
            candidate_signal(
                buyer="Eidsvoll kommune",
                evidence_quote=second_quote,
                source_file="meeting.md",
            ),
        ]
    )[0]

    assert [evidence.evidence_quote for evidence in signal.evidence] == [
        first_quote,
        second_quote,
    ]
    assert (
        first_quote not in signal.corroboration_notes
        or second_quote not in signal.corroboration_notes
    )


def test_load_candidate_signal_file_and_write_corroborated_output(
    tmp_path: Path,
) -> None:
    candidate = candidate_signal(
        buyer="Eidsvoll kommune",
        evidence_quote="Nytt IAM-system skal anskaffes for kommunen.",
        source_file="budget.md",
    )
    input_path = tmp_path / "candidate_signals.json"
    output_path = tmp_path / "corroborated_signals.json"
    input_path.write_text(
        json.dumps(
            {"candidates": [candidate.model_dump(mode="json")]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    loaded_candidates = load_candidate_signal_file(input_path)
    signals = corroborate_candidate_signals(loaded_candidates)
    write_corroborated_output(signals, output_path)

    assert loaded_candidates == (candidate,)
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert set(output) == {CORROBORATED_OUTPUT_KEY}
    assert CorroboratedSignal.model_validate(output[CORROBORATED_OUTPUT_KEY][0])


def test_load_candidate_signal_file_rejects_invalid_json(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_candidate_signal_file(invalid_path)


def test_load_candidate_signal_file_rejects_invalid_shape(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid-shape.json"
    invalid_path.write_text('{"signals": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="candidates list"):
        load_candidate_signal_file(invalid_path)


def candidate_signal(
    *,
    buyer: str,
    evidence_quote: str,
    source_file: str,
    category: str = "IAM",
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM,
) -> CandidateSignal:
    source = SourceDocument(
        title=source_file,
        source_type=SourceType.BUDGET,
        buyer=buyer,
        source_file=source_file,
    )
    return CandidateSignal(
        source=source,
        source_type=source.source_type,
        buyer=buyer,
        category=category,
        evidence_quote=evidence_quote,
        confidence=confidence,
        timing_estimate="2026",
        timing_notes="Budget period.",
        procurement_stage=ProcurementStage.BUDGETED,
        suggested_action="Monitor upcoming procurement activity.",
        uncertainty_notes="Test fixture.",
        rationale="Test fixture rationale.",
    )


def test_mirrored_documents_keep_pages_without_double_counting():
    candidates = [
        candidate_signal(
            buyer="Testdal",
            evidence_quote="Vi skal anskaffe nytt IAM-system.",
            source_file=path,
        ).model_copy(update={"document_sha256": "a" * 64, "page_number": 3})
        for path in ["first.pdf", "copy.pdf"]
    ]
    (signal,) = corroborate_candidate_signals(candidates)
    assert signal.corroboration_count == 1
    assert signal.confidence == ConfidenceLevel.MEDIUM
    assert all(
        e.page_number == 3 and e.document_sha256 == "a" * 64 for e in signal.evidence
    )
