from hashlib import sha256
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from app.extraction.chunking import chunk_extracted_document
from app.extraction.local_text import LocalDocumentConverter, extract_local_document
from app.extraction.models import ExtractedDocument
from app.signals.models import SourceDocument, SourceType

SAMPLES_DIR = Path("data/samples")


def test_extract_text_file_returns_source_and_text() -> None:
    extracted = extract_local_document(SAMPLES_DIR / "sample_strategy.txt")

    assert extracted.source.title == "sample_strategy.txt"
    assert extracted.source.source_file == "data/samples/sample_strategy.txt"
    assert "identitets- og tilgangsstyring" in extracted.text
    assert len(extracted.content_sha256) == 64


def test_extract_markdown_file_returns_source_and_text() -> None:
    extracted = extract_local_document(SAMPLES_DIR / "sample_minutes.md")

    assert extracted.source.title == "sample_minutes.md"
    assert "ny digital infrastruktur" in extracted.text


def test_extract_local_document_accepts_custom_title() -> None:
    extracted = extract_local_document(
        SAMPLES_DIR / "sample_strategy.txt",
        title="Digital strategy",
    )

    assert extracted.source.title == "Digital strategy"


def test_extract_local_document_accepts_source_type() -> None:
    extracted = extract_local_document(
        SAMPLES_DIR / "sample_strategy.txt",
        source_type=SourceType.STRATEGY_DOC,
    )

    assert extracted.source.source_type == SourceType.STRATEGY_DOC


def test_extract_local_document_accepts_buyer() -> None:
    extracted = extract_local_document(
        SAMPLES_DIR / "sample_strategy.txt",
        buyer="Eidsvoll kommune",
    )

    assert extracted.source.buyer == "Eidsvoll kommune"


def test_extract_local_document_can_use_injected_converter() -> None:
    class FakeConverter:
        def convert(
            self,
            path: Path | str,
            *,
            title: str | None = None,
            source_type: SourceType = SourceType.OTHER,
            buyer: str | None = None,
        ) -> ExtractedDocument:
            return ExtractedDocument(
                source=SourceDocument(
                    title=title or Path(path).name,
                    source_type=source_type,
                    buyer=buyer,
                    source_file=str(path),
                ),
                text="Converted by fake converter.",
                content_sha256="b" * 64,
            )

    extracted = extract_local_document(
        SAMPLES_DIR / "sample_strategy.txt",
        title="Injected title",
        source_type=SourceType.BUDGET,
        buyer="Fauske kommune",
        converter=FakeConverter(),
    )

    assert extracted.source.title == "Injected title"
    assert extracted.source.source_type == SourceType.BUDGET
    assert extracted.source.buyer == "Fauske kommune"
    assert extracted.text == "Converted by fake converter."


def test_real_pdf_keeps_blank_pages_in_physical_numbering(tmp_path: Path) -> None:
    pdf_path = tmp_path / "meeting.pdf"
    source = PdfReader("examples/fjordvik.pdf")
    writer = PdfWriter()
    writer.add_page(source.pages[0])
    writer.add_blank_page(width=600, height=800)
    writer.add_page(source.pages[1])
    writer.write(pdf_path)

    extracted = extract_local_document(pdf_path)

    assert extracted.content_sha256 == sha256(pdf_path.read_bytes()).hexdigest()
    assert len(extracted.pages) == 3
    assert extracted.pages[0] == source.pages[0].extract_text()
    assert extracted.pages[1] == ""
    assert extracted.pages[2] == source.pages[1].extract_text()
    assert [chunk.page_number for chunk in chunk_extracted_document(extracted)] == [
        1,
        3,
    ]


def test_pdf_without_text_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=600, height=800)
    writer.write(path)

    with pytest.raises(ValueError, match="extracted text is empty"):
        extract_local_document(path)


def test_form_feed_text_preserves_empty_pages_and_hashes_raw_bytes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "budget.txt"
    raw = "\ufeff\fInnhold\r\n\f\fBudsjett for Øya\f".encode("utf-8")
    path.write_bytes(raw)

    extracted = extract_local_document(path)

    assert extracted.pages == ("", "Innhold\r\n", "", "Budsjett for Øya", "")
    assert extracted.content_sha256 == sha256(raw).hexdigest()


def test_local_document_converter_matches_existing_wrapper() -> None:
    direct = LocalDocumentConverter().convert(SAMPLES_DIR / "sample_strategy.txt")
    wrapped = extract_local_document(SAMPLES_DIR / "sample_strategy.txt")

    assert direct == wrapped


def test_extract_local_document_rejects_unsupported_suffix(tmp_path: Path) -> None:
    unsupported_path = tmp_path / "document.docx"
    unsupported_path.write_text("Unsupported for this phase.", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported document type"):
        extract_local_document(unsupported_path)


def test_extract_local_document_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_local_document(tmp_path / "missing.txt")


def test_extract_local_document_rejects_empty_text(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.txt"
    empty_path.write_text("   \n\t", encoding="utf-8")

    with pytest.raises(ValueError, match="extracted text is empty"):
        extract_local_document(empty_path)
