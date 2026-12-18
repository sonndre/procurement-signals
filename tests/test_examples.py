"""Keep the quick start and the checked-in examples reproducible."""

import re
from pathlib import Path
from urllib.parse import urldefrag

from app.extraction.local_text import extract_local_document
from app.ingestion.municipal_budgets import DEFAULT_BUDGET_PDF_SOURCES
from app.signals.models import ApprovedSignal, CandidateSignal, ReportItem
from app.signals.review import (
    ReviewDecision,
    approve_candidate_signal,
    candidate_id,
    to_report_item,
)


def test_documentation_links_resolve_locally_or_cite_configured_budgets():
    root = Path.cwd().resolve()
    budgets = {source.source_url for source in DEFAULT_BUDGET_PDF_SOURCES.values()}
    for page in (
        Path("README.md"),
        *Path("docs").glob("*.md"),
        *Path("examples").glob("*.md"),
    ):
        links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", page.read_text(encoding="utf-8"))
        for link, fragment in map(urldefrag, links):
            if link.startswith("https://"):
                assert link in budgets, (page, link)
                assert re.fullmatch(r"page=[1-9]\d*", fragment), (page, fragment)
                continue
            target = (page.parent / link).resolve()
            assert target.is_relative_to(root) and target.exists(), (page, link)
            if fragment:
                headings = re.findall(
                    r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M
                )
                assert fragment in {h.lower().replace(" ", "-") for h in headings}
            # Windows can resolve wrong-case links that break on Linux.
            current = page.parent
            for part in Path(link).parts:
                if part != "..":
                    assert part in {entry.name for entry in current.iterdir()}, (
                        page,
                        link,
                    )
                current = current / part


def test_example_approval_and_report_use_the_actual_source_bytes():
    samples = Path("data/samples")
    candidate = CandidateSignal.model_validate_json(
        (samples / "candidate_signal.json").read_bytes()
    )
    expected = ApprovedSignal.model_validate_json(
        (samples / "approved_signal.json").read_bytes()
    )
    item = ReportItem.model_validate_json((samples / "report_item.json").read_bytes())
    source = candidate.source
    document = extract_local_document(
        source.source_file,
        buyer=source.buyer,
        title=source.title,
        source_type=source.source_type,
        document_date=source.document_date,
    )
    example_decision = ReviewDecision(
        candidate_id=candidate_id(candidate),
        action="approve",
        note=expected.review_note,
    )
    approved = approve_candidate_signal(candidate, document, example_decision)
    assert approved == expected
    assert to_report_item(approved) == item
