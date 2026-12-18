import re
from collections.abc import Iterator

from app.extraction.models import ExtractedDocument, TextChunk

DEFAULT_MAX_CHARACTERS = 1200
DEFAULT_OVERLAP_PARAGRAPHS = 1
PARAGRAPH_BREAK = re.compile(r"\r?\n(?:[ \t]*\r?\n)+")


def chunk_extracted_document(
    extracted_document: ExtractedDocument,
    max_characters: int = DEFAULT_MAX_CHARACTERS,
    overlap_paragraphs: int = DEFAULT_OVERLAP_PARAGRAPHS,
) -> tuple[TextChunk, ...]:
    if max_characters < 1:
        raise ValueError("max_characters must be at least 1")
    if overlap_paragraphs < 0:
        raise ValueError("overlap_paragraphs cannot be negative")

    chunks = []
    for page_number, page in enumerate(extracted_document.pages, start=1):
        for text in chunk_page(page, max_characters, overlap_paragraphs):
            chunks.append(
                TextChunk(
                    source=extracted_document.source,
                    document_sha256=extracted_document.content_sha256,
                    chunk_index=len(chunks),
                    page_number=page_number,
                    text=text,
                )
            )
    return tuple(chunks)


def chunk_page(page: str, limit: int, overlap: int) -> Iterator[str]:
    """Slice by offsets to preserve original line breaks and whitespace in quotes."""
    window: list[tuple[int, int]] = []
    cursor = 0
    for paragraph in PARAGRAPH_BREAK.split(page):
        text = paragraph.strip()
        if not text:
            continue
        start = page.index(text, cursor)
        end = cursor = start + len(text)
        if window and end - window[0][0] > limit:
            yield page[window[0][0] : window[-1][1]]
            # Overlap is best effort. Never exceed the limit just to keep context.
            window = window[-overlap:] if overlap else []
            window = [span for span in window if end - span[0] <= limit]

        if len(text) > limit:
            yield from split_long_paragraph(text, limit)
        else:
            window.append((start, end))

    if window:
        yield page[window[0][0] : window[-1][1]]


def split_long_paragraph(text: str, limit: int) -> Iterator[str]:
    """Prefer a nearby sentence, line or word boundary in dense PDF text."""
    start = 0
    while start < len(text):
        end = start + limit
        if end < len(text) and not text[end].isspace():
            search_start = start + limit // 2
            for boundary in (r"(?<=[.!?])\s", r"\n", r"\s"):
                matches = list(re.compile(boundary).finditer(text, search_start, end))
                if matches:
                    end = matches[-1].start()
                    break
        if part := text[start:end].strip():
            yield part
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
