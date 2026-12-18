import pytest

from app.extraction.chunking import chunk_extracted_document
from app.extraction.models import ExtractedDocument
from app.signals.models import SourceDocument, SourceType


def make_extracted_document(text: str) -> ExtractedDocument:
    return ExtractedDocument(
        source=SourceDocument(
            title="Sample document",
            source_type=SourceType.STRATEGY_DOC,
            source_file="data/samples/sample_strategy.txt",
        ),
        text=text,
        content_sha256="a" * 64,
    )


def test_chunk_extracted_document_preserves_source_metadata() -> None:
    extracted_document = make_extracted_document("alpha beta gamma delta")

    chunks = chunk_extracted_document(extracted_document, max_characters=50)

    assert len(chunks) == 1
    assert chunks[0].source == extracted_document.source
    assert chunks[0].document_sha256 == extracted_document.content_sha256
    assert chunks[0].chunk_index == 0


def test_chunk_extracted_document_splits_by_paragraph_window() -> None:
    extracted_document = make_extracted_document(
        "første avsnitt\n\nandre avsnitt\n\ntredje avsnitt"
    )

    chunks = chunk_extracted_document(
        extracted_document,
        max_characters=25,
        overlap_paragraphs=0,
    )

    assert [chunk.text for chunk in chunks] == [
        "første avsnitt",
        "andre avsnitt",
        "tredje avsnitt",
    ]


def test_chunk_extracted_document_includes_paragraph_overlap() -> None:
    extracted_document = make_extracted_document(
        "første avsnitt\n\nandre avsnitt\n\ntredje avsnitt"
    )

    chunks = chunk_extracted_document(
        extracted_document,
        max_characters=30,
        overlap_paragraphs=1,
    )

    assert [chunk.text for chunk in chunks] == [
        "første avsnitt\n\nandre avsnitt",
        "andre avsnitt\n\ntredje avsnitt",
    ]


def test_overlap_cannot_break_the_character_limit() -> None:
    document = make_extracted_document(
        "første avsnitt\n\nandre avsnitt\n\ntredje avsnitt"
    )

    chunks = chunk_extracted_document(document, max_characters=25, overlap_paragraphs=5)

    assert [chunk.text for chunk in chunks] == document.text.split("\n\n")


def test_chunks_keep_verbatim_whitespace_and_skip_blank_pages() -> None:
    document = make_extracted_document("\f  alpha\r\n \r\n beta  \f\f gamma \f")

    chunks = chunk_extracted_document(document)

    assert [chunk.text for chunk in chunks] == ["alpha\r\n \r\n beta", "gamma"]
    assert [chunk.page_number for chunk in chunks] == [2, 4]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    for chunk in chunks:
        assert chunk.text in document.pages[chunk.page_number - 1]


def test_dense_page_prefers_sentence_boundaries_then_words() -> None:
    document = make_extracted_document("Vi søker råd. Ny avtale skal vurderes snarest.")

    chunks = chunk_extracted_document(document, max_characters=20)

    assert [chunk.text for chunk in chunks] == [
        "Vi søker råd.",
        "Ny avtale skal",
        "vurderes snarest.",
    ]


def test_chunk_extracted_document_handles_long_paragraph() -> None:
    extracted_document = make_extracted_document("a" * 120)

    chunks = chunk_extracted_document(
        extracted_document,
        max_characters=50,
    )

    assert [len(chunk.text) for chunk in chunks] == [50, 50, 20]


@pytest.mark.parametrize(
    ("max_characters", "overlap_paragraphs"),
    [
        (0, 0),
        (50, -1),
    ],
)
def test_chunk_extracted_document_rejects_invalid_parameters(
    max_characters: int,
    overlap_paragraphs: int,
) -> None:
    extracted_document = make_extracted_document("text")

    with pytest.raises(ValueError):
        chunk_extracted_document(
            extracted_document,
            max_characters=max_characters,
            overlap_paragraphs=overlap_paragraphs,
        )
