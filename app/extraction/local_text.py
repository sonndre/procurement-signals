from __future__ import annotations

from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Protocol

from pypdf import PdfReader

from app.extraction.models import ExtractedDocument
from app.signals.models import SourceDocument, SourceType

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
PDF_SUFFIX = ".pdf"


class DocumentConverter(Protocol):
    def convert(
        self,
        path: Path | str,
        *,
        title: str | None = None,
        source_type: SourceType = SourceType.OTHER,
        buyer: str | None = None,
    ) -> ExtractedDocument: ...


class LocalDocumentConverter:
    def convert(
        self,
        path: Path | str,
        *,
        title: str | None = None,
        source_type: SourceType = SourceType.OTHER,
        buyer: str | None = None,
    ) -> ExtractedDocument:
        document_path = Path(path)
        if not document_path.exists():
            raise FileNotFoundError(document_path)
        if not document_path.is_file():
            raise ValueError("document path must point to a file")

        suffix = document_path.suffix.lower()
        if suffix not in TEXT_SUFFIXES and suffix != PDF_SUFFIX:
            raise ValueError(f"unsupported document type: {suffix or '<none>'}")

        # Hash and parse the same bytes, even if the file changes during extraction.
        raw_content = document_path.read_bytes()
        if suffix == PDF_SUFFIX:
            reader = PdfReader(BytesIO(raw_content))
            pages = tuple(page.extract_text() or "" for page in reader.pages)
        else:
            pages = tuple(raw_content.decode("utf-8-sig").split("\f"))

        return ExtractedDocument(
            source=SourceDocument(
                title=title or document_path.name,
                source_type=source_type,
                buyer=buyer,
                source_file=document_path.as_posix(),
            ),
            pages=pages,
            content_sha256=sha256(raw_content).hexdigest(),
        )


DEFAULT_DOCUMENT_CONVERTER = LocalDocumentConverter()


def extract_local_document(
    path: Path | str,
    title: str | None = None,
    source_type: SourceType = SourceType.OTHER,
    buyer: str | None = None,
    converter: DocumentConverter = DEFAULT_DOCUMENT_CONVERTER,
    *,
    document_date: date | None = None,
) -> ExtractedDocument:
    document = converter.convert(
        path,
        title=title,
        source_type=source_type,
        buyer=buyer,
    )
    if document_date is None:
        return document
    source = document.source.model_copy(update={"document_date": document_date})
    return document.model_copy(update={"source": source})
