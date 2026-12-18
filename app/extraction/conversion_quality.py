from __future__ import annotations

import re
from pathlib import Path

from app.extraction.local_text import DEFAULT_DOCUMENT_CONVERTER, DocumentConverter
from app.extraction.models import ExtractedDocument
from app.signals.models import SourceType

DEFAULT_TABLE_LABELS = (
    "Oppgradering av servere",
    "End of life",
    "tilgangsstyring",
    "optimalisering av lisenser",
    "Investeringer",
    "Driftskostnader",
)


def assess_conversion_quality(
    path: Path,
    *,
    converter: DocumentConverter = DEFAULT_DOCUMENT_CONVERTER,
) -> dict:
    extracted = converter.convert(
        path,
        source_type=SourceType.BUDGET,
    )
    return summarize_conversion_quality(extracted)


def summarize_conversion_quality(
    extracted: ExtractedDocument,
    *,
    labels: tuple[str, ...] = DEFAULT_TABLE_LABELS,
) -> dict:
    lines = extracted.text.splitlines()
    non_empty_lines = [line for line in lines if line.strip()]
    short_lines = [line for line in non_empty_lines if len(line.strip()) <= 3]

    return {
        "source_file": extracted.source.source_file,
        "content_sha256": extracted.content_sha256,
        "character_count": len(extracted.text),
        "line_count": len(lines),
        "garbled_text_indicators": {
            "replacement_character_count": extracted.text.count("\ufffd"),
            "nonbreaking_space_count": extracted.text.count("\xa0"),
            "very_short_line_ratio": safe_ratio(len(short_lines), len(non_empty_lines)),
        },
        "table_row_checks": [
            summarize_label_context(extracted.text, label) for label in labels
        ],
    }


def summarize_label_context(text: str, label: str) -> dict:
    context = find_context(text, label)
    return {
        "label": label,
        "present": context is not None,
        "nearby_numbers": nearby_numbers(context) if context is not None else [],
        "preview": context,
    }


def find_context(text: str, label: str, *, radius: int = 180) -> str | None:
    match = re.search(whitespace_flexible_pattern(label), text, flags=re.IGNORECASE)
    if match is None:
        return None
    start = max(match.start() - radius, 0)
    end = min(match.end() + radius, len(text))
    return compact_text(text[start:end])


def whitespace_flexible_pattern(label: str) -> str:
    escaped_parts = [re.escape(part) for part in label.split()]
    return r"\s+".join(escaped_parts)


def nearby_numbers(text: str) -> list[str]:
    return re.findall(r"\d[\d\s.,/-]*", text)[:12]


def compact_text(text: str) -> str:
    return " ".join(text.split())


def safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 4)
