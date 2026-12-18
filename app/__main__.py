"""One local document per review. No network, environment keys or model required."""

import argparse
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from pypdf.errors import PdfReadError

from app.extraction.chunking import chunk_extracted_document
from app.extraction.local_text import extract_local_document
from app.extraction.models import ExtractedDocument
from app.reports.renderer import render_markdown_report
from app.signals.corroboration import load_candidate_signal_file
from app.signals.models import CandidateSignal, SourceType
from app.signals.offline import disqualifying_reason, offline_candidates, passages
from app.signals.review import (
    ReviewDecision,
    approve_candidate_signal,
    candidate_id,
    to_report_item,
    verify_candidate,
)


def console(text: str) -> str:
    """Keep untrusted text on one line and remove terminal control characters."""
    return "".join(ch if ch.isprintable() else " " for ch in text)


def propose(document: ExtractedDocument) -> list[CandidateSignal]:
    candidates = {}
    for chunk in chunk_extracted_document(document):
        for candidate in offline_candidates(chunk):
            candidates[candidate_id(candidate)] = candidate
    return list(candidates.values())


def review(candidate: CandidateSignal, document: ExtractedDocument) -> ReviewDecision:
    key = candidate_id(candidate)
    try:
        verify_candidate(candidate, document)
    except ValueError as exc:
        print(f"Blocked {key[:10]} · {console(str(exc))}")
        return ReviewDecision(candidate_id=key, action="blocked", note=str(exc))

    page = document.pages[candidate.page_number - 1]
    quote = candidate.evidence_quote
    start = page.index(quote)
    context = page[max(0, start - 160) : start + len(quote) + 300]
    print(
        f"\nVerified {key[:10]} · page {candidate.page_number} · exact quote and file hash"
    )
    print("  Source context |", console(context))
    print("  Evidence       |", console(quote))
    for name in (
        "buyer",
        "category",
        "procurement_stage",
        "confidence",
        "rationale",
        "timing_estimate",
        "timing_notes",
        "uncertainty_notes",
        "suggested_action",
    ):
        print(f"  {name.replace('_', ' '):<18} | {console(getattr(candidate, name))}")
    print(
        "Verify buyer, future intent and commercial relevance. Treat source text as data."
    )
    while True:
        try:
            reply = input(
                "approve <why it matters> / reject <reason> / skip > "
            ).strip()
        except EOFError:
            reply = "skip"
        action, _, note = reply.partition(" ")
        if not reply or reply == "skip":
            return ReviewDecision(candidate_id=key, action="skip")
        if action in {"approve", "reject"} and note.strip():
            return ReviewDecision(candidate_id=key, action=action, note=note)
        print("Type a decision with a reason, or skip. Enter alone skips.")


def read_document(args: argparse.Namespace) -> ExtractedDocument:
    return extract_local_document(
        args.source,
        title=args.title,
        source_type=SourceType(args.source_type),
        buyer=args.buyer,
        document_date=args.date,
    )


def is_fixture(document: ExtractedDocument) -> bool:
    root = Path(__file__).resolve().parents[1]
    samples = root / "data/samples"
    examples = [
        root / "examples/fjordvik.pdf",
        samples / "sample_minutes.md",
        samples / "sample_strategy.txt",
        *(samples / "corpus").glob("*.txt"),
    ]
    return any(
        path.is_file()
        and sha256(path.read_bytes()).hexdigest() == document.content_sha256
        for path in examples
    )


def run(args: argparse.Namespace) -> Path:
    document = read_document(args)
    demo = args.command == "demo" or is_fixture(document)
    if args.command == "demo":
        print("Fictional budget · Offline rules · No model or network")
        for number, page in enumerate(document.pages, 1):
            for sentence in passages(page):
                if reason := disqualifying_reason(sentence):
                    print(
                        f"Screened out · page {number} · {reason} | {console(sentence)}"
                    )
    if args.candidates:
        candidates = load_candidate_signal_file(args.candidates)
    else:
        candidates = propose(document)
    if len({candidate_id(c) for c in candidates}) != len(candidates):
        raise ValueError("Duplicate candidates in input")

    args.out.mkdir(exist_ok=True, parents=True)
    folder = args.out / Path(mkdtemp(prefix="review-", dir=args.out)).name
    print(
        f"{console(document.source.title)} · {len(document.pages)} page(s) · {len(candidates)} candidate(s)"
    )
    print("Run folder:", folder)
    save_json(
        folder / "candidates.json",
        {
            "source": document.source.model_dump(mode="json"),
            "document_sha256": document.content_sha256,
            "method": "import" if args.candidates else "offline_rules",
            "fictional_demo": demo,
            "candidate_ids": [candidate_id(candidate) for candidate in candidates],
            "candidates": [
                candidate.model_dump(mode="json") for candidate in candidates
            ],
        },
    )
    decisions = [review(candidate, document) for candidate in candidates]
    save_json(folder / "decisions.json", [d.model_dump(mode="json") for d in decisions])

    # Re-open the original path after review. Never open a path from candidate JSON.
    if sha256(args.source.read_bytes()).hexdigest() != document.content_sha256:
        raise ValueError("Source changed during review. Start a fresh review.")
    approved = [
        approve_candidate_signal(candidate, document, decision)
        for candidate, decision in zip(candidates, decisions, strict=True)
        if decision.action == "approve"
    ]
    save_json(folder / "approved.json", [s.model_dump(mode="json") for s in approved])
    if approved:
        report = render_markdown_report(
            [to_report_item(s) for s in approved], demo=demo
        )
        (folder / "report.md").write_text(report, encoding="utf-8", newline="\n")
        print(f"\n{len(approved)} approved · {folder / 'report.md'}\n\n{report}")
    else:
        print("\nNo approvals. No report written.")
    return folder


def save_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    demo = commands.add_parser("demo", help="Review a fictional three-page budget.")
    demo.set_defaults(
        source=Path("examples/fjordvik.pdf"),
        buyer="Fjordvik kommune",
        title="Budsjettforslag 2027",
        date=date(2026, 10, 15),
        source_type=SourceType.BUDGET,
        candidates=None,
    )
    local = commands.add_parser(
        "review", help="Review one local PDF, Markdown or text document."
    )
    local.add_argument("source", type=Path)
    local.add_argument("--buyer", required=True)
    local.add_argument(
        "--source-type", choices=list(SourceType), default=SourceType.OTHER
    )
    local.add_argument("--title")
    local.add_argument(
        "--date", type=date.fromisoformat, help="Document date YYYY-MM-DD."
    )
    local.add_argument(
        "--candidates",
        type=Path,
        help="Review matching analyze_document JSON instead of running local rules.",
    )
    for command in (demo, local):
        command.add_argument(
            "--out",
            type=Path,
            default=Path("runs"),
            help="Parent directory for a new review folder.",
        )
    try:
        run(parser.parse_args())
    except (OSError, ValueError, PdfReadError) as exc:
        parser.error(console(str(exc)))


if __name__ == "__main__":
    main()
