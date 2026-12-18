"""Format reviewed data as Markdown without interpreting embedded markup."""

import html
import re
import unicodedata
from collections.abc import Sequence
from pathlib import PureWindowsPath
from urllib.parse import urlsplit

from app.signals.models import ReportItem, SourceDocument


def literal(value: str) -> str:
    # Keep fields on one line. Escape HTML, Markdown links/images and inline syntax.
    value = "".join(
        ch if unicodedata.category(ch) not in {"Cc", "Cf"} else " " for ch in value
    )
    text = html.escape(value, quote=False)
    text = re.sub(r"([\\`*_\[\]~|])", r"\\\1", text)
    return text.replace("://", "&#58;//")


def render_markdown_report(
    report_items: Sequence[ReportItem],
    *,
    demo: bool = False,
) -> str:
    if not report_items:
        raise ValueError("at least one report item is required")
    sections = ["# Procurement Signal Report"]
    if demo:
        sections.append(
            "**Fictional example** · The source and buyer are synthetic. "
            "This example illustrates a review decision."
        )
    sections.append(
        "These plans may change. Check the latest decisions and notices before acting."
    )
    sections.extend(
        render_report_item(item, index)
        for index, item in enumerate(report_items, start=1)
    )
    return "\n\n".join(sections) + "\n"


def render_report_item(item: ReportItem, index: int) -> str:
    lines = [
        f"## {index}. {literal(item.title)}",
        "",
        f"**Buyer:** {literal(item.buyer)}",
        f"**Category:** {literal(item.category)}",
        f"**Likely need:** {literal(item.likely_need)}",
        "",
        "**Evidence:**",
        "",
        *(f"> {literal(line)}" for line in item.evidence.splitlines()),
        "",
        f"**Why it matters:** {literal(item.why_it_matters)}",
        f"**Timing estimate:** {literal(item.timing_estimate)}",
    ]
    if item.timing_notes:
        lines.append(f"**Timing notes:** {literal(item.timing_notes)}")
    lines.extend(
        [
            f"**Confidence:** {item.confidence.value.title()}",
            f"**Suggested action:** {literal(item.suggested_action)}",
        ]
    )
    if item.uncertainty_notes:
        lines.append(f"**Uncertainty:** {literal(item.uncertainty_notes)}")
    lines.extend(["", f"**Source type:** {item.source.source_type.value}"])
    ref = format_source(item.source)
    if item.source.document_date:
        ref += f" · {item.source.document_date.isoformat()}"
    if item.page_number:
        ref += f" · page {item.page_number}"
    lines.append(f"**Source:** {ref}")
    if item.document_sha256:
        lines.append(f"**File SHA-256:** `{item.document_sha256}`")
    return "\n".join(
        line + "\\" if line.startswith("**") and following.startswith("**") else line
        for line, following in zip(lines, lines[1:] + [""])
    )


def format_source(source: SourceDocument) -> str:
    if source.source_url:
        url = source.source_url
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or re.search(r'[\s()<>\[\]\\`"]', url)
        ):
            raise ValueError("Unsafe report source URL")
        return f"[{literal(source.title)}]({url})"
    filename = PureWindowsPath(source.source_file or "").name
    if "`" in filename or not filename.isprintable():
        raise ValueError("Unsafe source filename")
    return f"{literal(source.title)} - `{filename}`"
