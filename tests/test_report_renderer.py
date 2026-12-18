import pytest

from app.reports.renderer import render_markdown_report
from app.signals.models import ConfidenceLevel, ReportItem, SourceDocument, SourceType


def make_report_item(**overrides: object) -> ReportItem:
    values = {
        "title": "Possible IAM modernization need",
        "buyer": "Example kommune",
        "category": "Cybersecurity",
        "likely_need": "Identity and access management improvements.",
        "evidence": "Kommunen skal styrke identitets- og tilgangsstyring.",
        "why_it_matters": "IAM suppliers may want to monitor planning documents.",
        "timing_estimate": "Possible activity within 6-18 months.",
        "timing_notes": "Timing is inferred from the planning document.",
        "confidence": ConfidenceLevel.MEDIUM,
        "suggested_action": "Monitor next committee meeting.",
        "source": SourceDocument(
            title="Digitaliseringsstrategi 2026",
            source_type=SourceType.STRATEGY_DOC,
            source_url="https://example.test/document",
        ),
        "uncertainty_notes": "Timing and procurement route are not yet clear.",
    }
    values.update(overrides)
    return ReportItem(**values)


def test_render_markdown_report_includes_required_report_fields() -> None:
    report = render_markdown_report([make_report_item()])

    assert report.startswith("# Procurement Signal Report")
    assert "## 1. Possible IAM modernization need" in report
    assert "**Buyer:** Example kommune" in report
    assert "**Category:** Cybersecurity" in report
    assert "**Likely need:** Identity and access management improvements." in report
    assert "> Kommunen skal styrke identitets- og tilgangsstyring." in report
    assert (
        "**Why it matters:** IAM suppliers may want to monitor planning documents."
        in report
    )
    assert "**Timing estimate:** Possible activity within 6-18 months." in report
    assert "**Timing notes:** Timing is inferred from the planning document." in report
    assert "**Confidence:** Medium" in report
    assert "**Suggested action:** Monitor next committee meeting." in report


def test_render_markdown_report_includes_uncertainty_notes() -> None:
    report = render_markdown_report([make_report_item()])

    assert "**Uncertainty:** Timing and procurement route are not yet clear." in report


def test_render_markdown_report_omits_missing_uncertainty_notes() -> None:
    report = render_markdown_report([make_report_item(uncertainty_notes=None)])

    assert "**Uncertainty:**" not in report


def test_render_markdown_report_omits_missing_timing_notes() -> None:
    report = render_markdown_report([make_report_item(timing_notes=None)])

    assert "**Timing notes:**" not in report


def test_render_markdown_report_formats_source_url_as_link() -> None:
    report = render_markdown_report([make_report_item()])

    assert (
        "**Source:** [Digitaliseringsstrategi 2026](https://example.test/document)"
        in report
    )


def test_render_markdown_report_formats_source_file_reference() -> None:
    report_item = make_report_item(
        source=SourceDocument(
            title="Meeting minutes",
            source_type=SourceType.MEETING_MINUTES,
            source_file="data/samples/meeting-minutes.pdf",
        )
    )

    report = render_markdown_report([report_item])

    assert "**Source:** Meeting minutes - `meeting-minutes.pdf`" in report
    assert "data/samples/" not in report


def test_render_markdown_report_includes_source_type() -> None:
    report = render_markdown_report([make_report_item()])

    assert "**Source type:** strategy_doc" in report


def test_render_markdown_report_numbers_multiple_items() -> None:
    first_item = make_report_item(title="First signal")
    second_item = make_report_item(title="Second signal")

    report = render_markdown_report([first_item, second_item])

    assert "## 1. First signal" in report
    assert "## 2. Second signal" in report


def test_render_markdown_report_rejects_empty_report() -> None:
    with pytest.raises(ValueError, match="at least one report item"):
        render_markdown_report([])


def test_markup_and_control_characters_in_reviewed_fields_are_inert():
    item = make_report_item(
        title="Hidden\n# Forgery",
        evidence="Line one.\n![load](https://example.test/pixel) <img src=x>",
        suggested_action="\x1b[31m[click](javascript:alert)",
    )
    report = render_markdown_report([item])
    assert "\n# Forgery" not in report and "<img" not in report
    assert "\n> Line one.\n> " in report
    assert "![" not in report and r"\[click\]" in report
    assert r"\[load\](https&#58;//example.test/pixel)" in report
    assert "\x1b" not in report


@pytest.mark.parametrize(
    "url",
    ["javascript:alert", "file:///x", "https://a.test/)bad", "https://user@a.test/"],
)
def test_reject_unsafe_source_url(url):
    item = make_report_item(source=SourceDocument(title="Plan", source_url=url))
    with pytest.raises(ValueError, match="Unsafe"):
        render_markdown_report([item])
