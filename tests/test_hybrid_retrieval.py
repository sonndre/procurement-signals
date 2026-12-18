from __future__ import annotations

import sys
from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from app.analyze_document import rank_chunks_by_relevance, select_chunks_for_analysis
from app.extraction.hybrid_retrieval import (
    SentenceTransformerEmbedder,
    contains_distinctive_it_term,
    rank_chunks_by_lexical_score,
    rank_chunks_by_semantic_similarity,
    rank_chunks_hybrid,
    reciprocal_rank_fusion,
    semantic_domain_scores,
    semantic_similarity_scores,
)
from app.extraction.models import TextChunk
from app.signals.models import SourceDocument, SourceType

INFRA_ANCHOR = "kommunal IT-infrastruktur anskaffelse"


class FakeEmbedder:
    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool = True,
    ) -> list[list[float]]:
        return [fake_vector(sentence) for sentence in sentences]


def test_semantic_similarity_ranks_infra_procurement_above_off_vertical() -> None:
    infra_procurement = make_chunk(
        "Kommunen planlegger utskifting av brannmur og seks aksesspunkter.",
        chunk_index=1,
    )
    climate_procurement = make_chunk(
        "Kommunen bruker innkjøp og anskaffelser strategisk for å redusere klimaavtrykk.",
        chunk_index=2,
    )

    scores = semantic_similarity_scores(
        [infra_procurement, climate_procurement],
        anchors=[INFRA_ANCHOR],
        embedder=FakeEmbedder(),
    )

    assert scores[0] > scores[1]
    assert rank_chunks_by_semantic_similarity(
        [climate_procurement, infra_procurement],
        anchors=[INFRA_ANCHOR],
        embedder=FakeEmbedder(),
    ) == [infra_procurement, climate_procurement]


def test_domain_scoring_ranks_it_network_above_negative_domains() -> None:
    network_procurement = make_chunk(
        "Det planlegges utskifting av kjernerutere, svitsjer og brannmur.",
        chunk_index=1,
    )
    healthcare_technology = make_chunk(
        "Det skal anskaffes digitalt tilsyn og helseteknologi i sykehjem.",
        chunk_index=2,
    )
    physical_infrastructure = make_chunk(
        "Det planlegges oppgradering av vann, avløp, deponi og bygg.",
        chunk_index=3,
    )
    climate_procurement = make_chunk(
        "Kommunen investerer i solenergi, ladepunkter og klimatiltak.",
        chunk_index=4,
    )

    scores = semantic_domain_scores(
        [
            network_procurement,
            healthcare_technology,
            physical_infrastructure,
            climate_procurement,
        ],
        embedder=FakeEmbedder(),
    )

    assert scores[0].domain_score > scores[1].domain_score
    assert scores[0].domain_score > scores[2].domain_score
    assert scores[0].domain_score > scores[3].domain_score


def test_reciprocal_rank_fusion_combines_rankings_deterministically() -> None:
    fused = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["b", "c", "a"],
        ],
        k=60,
    )

    assert [item for item, _ in fused] == ["b", "a", "c"]


def test_hybrid_ranking_semantically_rescues_known_infra_signal() -> None:
    generic_procurement = make_chunk(
        "Budsjett og økonomiplan omtaler generelle anskaffelser.",
        chunk_index=1,
    )
    off_vertical_procurement = make_chunk(
        "Det er planlagt investering i ladepunkter for kommunale biler.",
        chunk_index=2,
    )
    infra_signal_without_recall_keyword = make_chunk(
        "Kommunen skal bytte access points og firewall i administrasjonsnettet.",
        chunk_index=3,
    )

    ranked = rank_chunks_hybrid(
        [
            generic_procurement,
            off_vertical_procurement,
            infra_signal_without_recall_keyword,
        ],
        anchors=[INFRA_ANCHOR],
        embedder=FakeEmbedder(),
        semantic_recall_limit=2,
    )

    assert infra_signal_without_recall_keyword in ranked[:2]


def test_semantic_recall_rescues_distinctive_it_chunk_outside_lexical_recall() -> None:
    generic_procurement = make_chunk(
        "Budsjett og økonomiplan omtaler generelle anskaffelser.",
        chunk_index=1,
    )
    distinctive_it_without_recall_keyword = make_chunk(
        "Cisco core rutere må skiftes fordi supportperioden utløper.",
        chunk_index=2,
    )

    ranked = rank_chunks_hybrid(
        [generic_procurement, distinctive_it_without_recall_keyword],
        embedder=FakeEmbedder(),
        semantic_recall_limit=1,
    )

    assert distinctive_it_without_recall_keyword in ranked
    assert contains_distinctive_it_term(distinctive_it_without_recall_keyword.text)


def test_distinctive_it_gate_blocks_generic_physical_semantic_only_promotion() -> None:
    generic_physical_infrastructure = make_chunk(
        "Avfallssug og nedgravde containere krever oppgradering av infrastruktur.",
        chunk_index=1,
    )

    ranked = rank_chunks_hybrid(
        [generic_physical_infrastructure],
        embedder=FakeEmbedder(),
        semantic_recall_limit=1,
    )

    assert ranked == []
    assert not contains_distinctive_it_term(generic_physical_infrastructure.text)


def test_off_vertical_procurement_ranks_lower_under_hybrid_than_keyword_only() -> None:
    off_vertical_procurement = make_chunk(
        "Klimastrategi omtaler anskaffelse, anskaffe, anbud, avtale, fornyelse, "
        "investering, konkurranse, modernisering, planlagt rammeavtale, "
        "systembytte, utskifting, infrastruktur og nettverk av ladepunkter.",
        chunk_index=1,
    )
    neutral_procurement = make_chunk(
        "Budsjett og økonomiplan omtaler generelle investeringer.",
        chunk_index=2,
    )
    infra_procurement = make_chunk(
        "Kommunen planlegger utskifting av brannmur og seks aksesspunkter.",
        chunk_index=3,
    )

    chunks = [off_vertical_procurement, neutral_procurement, infra_procurement]
    keyword_only_ranked = rank_chunks_by_lexical_score(chunks)
    keyword_only_rank = keyword_only_ranked.index(off_vertical_procurement) + 1
    hybrid_ranked = rank_chunks_hybrid(
        chunks,
        anchors=[INFRA_ANCHOR],
        embedder=FakeEmbedder(),
        semantic_recall_limit=3,
    )
    hybrid_rank = hybrid_ranked.index(off_vertical_procurement) + 1

    assert keyword_only_rank == 1
    assert hybrid_rank > keyword_only_rank
    assert hybrid_ranked[0] == infra_procurement


def test_lexical_mode_output_is_unchanged_by_hybrid_scoring() -> None:
    first = make_chunk(
        "Budsjett omtaler anskaffelse av nytt fagsystem.",
        chunk_index=1,
    )
    second = make_chunk(
        "Budsjett omtaler generelle investeringer.",
        chunk_index=2,
    )

    chunks = [second, first]

    assert (
        select_chunks_for_analysis(
            chunks,
            max_chunks=2,
            filter_text=None,
            retrieval_mode="lexical",
            embedder=ExplodingEmbedder(),
        )
        == rank_chunks_by_relevance(chunks)[:2]
    )


class ExplodingEmbedder:
    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool = True,
    ) -> list[list[float]]:
        raise AssertionError("lexical mode must not call the embedder")


def fake_vector(text: str) -> list[float]:
    normalized = text.casefold()
    positive = any(
        term in normalized
        for term in (
            "access",
            "aksess",
            "azure",
            "brannmur",
            "cisco",
            "datanett",
            "datasenter",
            "driftsavtale",
            "fagsystem",
            "firewall",
            "iam",
            "ikt",
            "it-infrastruktur",
            "intune",
            "ipv6",
            "kjerneruter",
            "m365",
            "microsoft",
            "nettverk",
            "router",
            "ruter",
            "server",
            "soc",
            "svitsj",
            "switch",
            "tilgang",
        )
    )
    negative = any(
        term in normalized
        for term in (
            "avfall",
            "avløp",
            "bygg",
            "deponi",
            "digitalt tilsyn",
            "ehelse",
            "epj",
            "helse",
            "klima",
            "lade",
            "omsorg",
            "pasient",
            "pensjon",
            "solenergi",
            "sykkel",
            "vann",
            "veg",
            "vei",
            "ventilasjon",
            "velferd",
        )
    )
    strongly_positive = any(
        term in normalized
        for term in (
            "access",
            "aksess",
            "brannmur",
            "cisco",
            "datanett",
            "fagsystem",
            "firewall",
            "iam",
            "kjerneruter",
            "nettverksinfrastruktur",
            "nettverksutstyr",
            "ruter",
            "svitsj",
            "switch",
        )
    )
    if positive and negative and strongly_positive:
        return [1.0, 0.25, 0.0]
    if positive and negative:
        return [0.25, 1.0, 0.0]
    if positive:
        return [1.0, 0.0, 0.0]
    if negative:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


def make_chunk(text: str, *, chunk_index: int) -> TextChunk:
    return TextChunk(
        source=SourceDocument(
            title="Example budget",
            source_type=SourceType.BUDGET,
            source_file="data/raw/test/example.md",
        ),
        document_sha256="a" * 64,
        chunk_index=chunk_index,
        text=text,
    )


def test_optional_model_loader_only_uses_cached_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_model(name: str, *, local_files_only: bool) -> None:
        assert local_files_only
        raise OSError("no cache")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=fake_model),
    )
    with pytest.raises(RuntimeError, match="needs a local copy"):
        SentenceTransformerEmbedder().encode(["test"])


def test_missing_optional_dependency_explains_how_to_proceed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match="optional hybrid extra"):
        SentenceTransformerEmbedder().encode(["test"])
