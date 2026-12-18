import json
from pathlib import Path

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

SAMPLES_DIR = Path("data/samples")


def load_sample(name: str) -> str:
    return (SAMPLES_DIR / name).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("model_type", "fixture_name"),
    [
        (SourceDocument, "source_document.json"),
        (CandidateSignal, "candidate_signal.json"),
        (ApprovedSignal, "approved_signal.json"),
        (ReportItem, "report_item.json"),
    ],
)
def test_sample_json_fixtures_validate(model_type: type, fixture_name: str) -> None:
    parsed_model = model_type.model_validate_json(load_sample(fixture_name))

    assert parsed_model is not None


@pytest.mark.parametrize(
    ("model_type", "fixture_name"),
    [
        (SourceDocument, "source_document.json"),
        (CandidateSignal, "candidate_signal.json"),
        (ApprovedSignal, "approved_signal.json"),
        (ReportItem, "report_item.json"),
    ],
)
def test_models_round_trip_through_json(model_type: type, fixture_name: str) -> None:
    parsed_model = model_type.model_validate_json(load_sample(fixture_name))
    round_tripped_model = model_type.model_validate_json(parsed_model.model_dump_json())

    assert round_tripped_model == parsed_model


def test_approved_signal_json_uses_confidence_value() -> None:
    approved_signal = ApprovedSignal.model_validate_json(
        load_sample("approved_signal.json")
    )
    serialized = json.loads(approved_signal.model_dump_json())

    assert serialized["confidence"] == ConfidenceLevel.MEDIUM.value


def test_approved_signal_json_uses_source_type_value() -> None:
    approved_signal = ApprovedSignal.model_validate_json(
        load_sample("approved_signal.json")
    )
    serialized = json.loads(approved_signal.model_dump_json())

    assert serialized["source_type"] == SourceType.STRATEGY_DOC.value


def test_report_item_fixture_rejects_missing_source_reference() -> None:
    fixture = json.loads(load_sample("report_item.json"))
    fixture["source"]["source_url"] = None
    fixture["source"]["source_file"] = None

    with pytest.raises(ValidationError):
        ReportItem.model_validate(fixture)
