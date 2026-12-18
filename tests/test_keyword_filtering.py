from app.extraction.chunking import chunk_extracted_document
from app.extraction.keywords import (
    filter_relevant_chunks,
    keyword_matches,
    keyword_relevance_score,
)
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
        content_sha256="b" * 64,
    )


def test_keyword_matches_norwegian_cybersecurity_terms() -> None:
    matches = keyword_matches(
        "Kommunen skal styrke informasjonssikkerhet og tilgangsstyring."
    )

    assert "informasjonssikkerhet" in matches
    assert "tilgangsstyring" in matches


def test_keyword_matches_procurement_and_budget_terms() -> None:
    matches = keyword_matches(
        "Tiltaket er lagt inn i økonomiplanen som en anskaffelse."
    )

    assert "økonomiplan" in matches
    assert "anskaffelse" in matches


def test_keyword_matches_are_case_insensitive() -> None:
    matches = keyword_matches("Kommunen vurderer NYTT FAGSYSTEM.")

    assert "fagsystem" in matches


def test_keyword_matches_return_empty_tuple_for_irrelevant_text() -> None:
    assert keyword_matches("Dette avsnittet handler om åpningstider.") == ()


def test_filter_relevant_chunks_keeps_chunks_with_recall_keywords() -> None:
    extracted_document = make_extracted_document(
        "Dette handler om åpningstider.\n\n"
        "Kommunen vurderer nytt fagsystem og anskaffelse.\n\n"
        "Ren informasjon uten innkjøpssignal."
    )
    chunks = chunk_extracted_document(
        extracted_document,
        max_characters=80,
        overlap_paragraphs=0,
    )

    relevant_chunks = filter_relevant_chunks(chunks)

    assert len(relevant_chunks) == 1
    assert "nytt fagsystem" in relevant_chunks[0].text


def test_filter_relevant_chunks_keeps_hard_negative_lookalikes() -> None:
    extracted_document = make_extracted_document(
        "Kommunen har gått til anskaffelse av velferdsteknologi."
    )
    chunks = chunk_extracted_document(extracted_document)

    relevant_chunks = filter_relevant_chunks(chunks)

    assert len(relevant_chunks) == 1


def test_keyword_relevance_score_rewards_procurement_context_infrastructure() -> None:
    procurement_context_infrastructure = (
        "I 2027 er det planlagt større investeringer i form av utskifting "
        "av aksesspunkter samt brannmur."
    )
    operational_infrastructure = (
        "IT sørger for sikker og stabil drift for kommunens infrastruktur, "
        "nettverk, telefoni."
    )

    assert keyword_relevance_score(procurement_context_infrastructure) > (
        keyword_relevance_score(operational_infrastructure)
    )


def test_keyword_relevance_score_keeps_incidental_generic_mentions_low() -> None:
    procurement_context_infrastructure = (
        "I 2027 er det planlagt større investeringer i form av utskifting "
        "av aksesspunkter samt brannmur."
    )
    incidental_generic_mention = "Dette avsnittet viser kun samlet budsjett."

    assert keyword_relevance_score(procurement_context_infrastructure) > (
        keyword_relevance_score(incidental_generic_mention)
    )
