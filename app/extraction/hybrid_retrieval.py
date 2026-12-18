from __future__ import annotations

from collections.abc import Hashable, Sequence
from math import sqrt
from typing import NamedTuple, Protocol, TypeVar

from app.extraction.keywords import filter_relevant_chunks, keyword_relevance_score
from app.extraction.models import TextChunk
from app.signals.grounding import normalize_for_evidence_match

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_RRF_K = 60
DEFAULT_SEMANTIC_RECALL_LIMIT = 80
NEGATIVE_DOMAIN_PENALTY = 0.75
LOW_DOMAIN_MARGIN_THRESHOLD = 0.03
LOW_DOMAIN_MARGIN_DEMOTION = 1.0
STRONG_DOMAIN_MARGIN_THRESHOLD = 0.12
NEGATIVE_DOMAIN_FUSED_DEMOTION = 0.006

POSITIVE_SEMANTIC_ANCHORS = (
    (
        "Planlagt anskaffelse eller utskifting av kommunalt nettverksutstyr: "
        "kjernerutere, rutere, svitsjer, switcher, aksesspunkter, brannmur, "
        "firewall, datanettverk eller økt kapasitet på internettilgang."
    ),
    (
        "Kommunal server- og plattformmodernisering: servere, datasentre, "
        "serverplattform, PC-infrastruktur, teknisk IT-plattform, levetidsutløp "
        "og sikkerhetsoppdateringer."
    ),
    (
        "Skyplattform, Azure, Microsoft 365, M365, lisensavtale, "
        "Microsoftavtale, Intune, IPv6 og migrering fra lokal drift til "
        "skyløsninger."
    ),
    (
        "IAM, identitetsstyring, tilgangsstyring, PAM, SOC, "
        "sikkerhetsovervåking, EDR, UEM og informasjonssikkerhet knyttet til "
        "konkrete IT-systemer eller tekniske sikkerhetstiltak."
    ),
    (
        "IKT-driftsavtale, driftsanbud IKT, ekstern drift, support, "
        "forvaltning av systemportefølje, IT-operasjoner og tjenesteavtale for "
        "kommunens digitale plattform."
    ),
    (
        "Nytt fagsystem, administrativt system, innkrevingssystem, HR- og "
        "økonomisystem, arkivsystem, saksbehandlingssystem eller digital løsning "
        "for kommunal administrasjon."
    ),
)

SEMANTIC_ANCHORS = POSITIVE_SEMANTIC_ANCHORS

NEGATIVE_SEMANTIC_ANCHORS = (
    (
        "Helseteknologi, velferdsteknologi, digitalt tilsyn, omsorgskamera, "
        "pasientjournal, EPJ, eHelse, medisinsk utstyr og tekniske hjelpemidler "
        "i helse- og omsorgstjenester."
    ),
    (
        "Fysisk infrastruktur: vei, veg, vann, avløp, renovasjon, deponi, "
        "avfall, avfallssug, nedgravde containere, bygg, eiendom, formålsbygg, "
        "ventilasjon, VVS, SD-anlegg og tekniske anlegg i bygninger."
    ),
    (
        "Klima, energi, solenergi, ENØK, ladepunkter, ladestasjoner, "
        "elbiler, byggematerialer, ombruk, sirkularitet og miljøtiltak."
    ),
    (
        "Generelle budsjettabeller, finansiering, renter, avskrivninger, fond, "
        "KPI, netto driftsresultat, tilskudd og investeringstabeller uten IT-faglig "
        "anskaffelsestema."
    ),
)

DISTINCTIVE_IT_TERMS = (
    "access point",
    "aksesspunkt",
    "azure",
    "brannmur",
    "cisco",
    "datanettverk",
    "datasenter",
    "driftsanbud ikt",
    "driftsavtale",
    "fagsystem",
    "firewall",
    "iam",
    "identitetsstyring",
    "ikt-drift",
    "ikt-infrastruktur",
    "informasjonssikkerhet",
    "intune",
    "ipv6",
    "kjerneruter",
    "m365",
    "microsoft",
    "nettverksinfrastruktur",
    "nettverksutstyr",
    "pc-infrastruktur",
    "router",
    "ruter",
    "server",
    "soc",
    "svitsj",
    "switch",
    "tilgangsstyring",
)


class SemanticDomainScore(NamedTuple):
    positive_score: float
    negative_score: float
    domain_score: float

    @property
    def margin(self) -> float:
        return self.positive_score - self.negative_score


class Embedder(Protocol):
    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool = True,
    ) -> Sequence[Sequence[float]]:
        pass


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: object | None = None

    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool = True,
    ) -> Sequence[Sequence[float]]:
        return self.model.encode(
            list(sentences),
            normalize_embeddings=normalize_embeddings,
        )

    @property
    def model(self) -> object:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise RuntimeError(
                    "Hybrid retrieval needs the optional hybrid extra. "
                    "Use lexical retrieval or install with uv sync --locked --extra hybrid."
                ) from None
            try:
                self._model = SentenceTransformer(
                    self.model_name, local_files_only=True
                )
            except OSError:
                raise RuntimeError(
                    f"Hybrid retrieval needs a local copy of {self.model_name}. "
                    "Use --retrieval-mode lexical if the model is unavailable."
                ) from None
        return self._model


def semantic_similarity_scores(
    chunks: Sequence[TextChunk],
    anchors: Sequence[str] = SEMANTIC_ANCHORS,
    embedder: Embedder | None = None,
) -> list[float]:
    if not chunks:
        return []
    if not anchors:
        return [0.0 for _ in chunks]

    active_embedder = embedder or SentenceTransformerEmbedder()
    anchor_vectors = encode_texts(active_embedder, anchors)
    chunk_vectors = encode_texts(active_embedder, [chunk.text for chunk in chunks])

    return [
        max(
            cosine_similarity(chunk_vector, anchor_vector)
            for anchor_vector in anchor_vectors
        )
        for chunk_vector in chunk_vectors
    ]


def semantic_domain_scores(
    chunks: Sequence[TextChunk],
    positive_anchors: Sequence[str] = POSITIVE_SEMANTIC_ANCHORS,
    negative_anchors: Sequence[str] = NEGATIVE_SEMANTIC_ANCHORS,
    embedder: Embedder | None = None,
) -> list[SemanticDomainScore]:
    if not chunks:
        return []

    active_embedder = embedder or SentenceTransformerEmbedder()
    positive_vectors = encode_texts(active_embedder, positive_anchors)
    negative_vectors = encode_texts(active_embedder, negative_anchors)
    chunk_vectors = encode_texts(active_embedder, [chunk.text for chunk in chunks])

    scores = []
    for chunk_vector in chunk_vectors:
        positive_score = max_similarity(chunk_vector, positive_vectors)
        negative_score = max_similarity(chunk_vector, negative_vectors)
        scores.append(
            SemanticDomainScore(
                positive_score=positive_score,
                negative_score=negative_score,
                domain_score=adjusted_domain_score(positive_score, negative_score),
            )
        )
    return scores


def adjusted_domain_score(positive_score: float, negative_score: float) -> float:
    score = positive_score - (NEGATIVE_DOMAIN_PENALTY * negative_score)
    if positive_score - negative_score <= LOW_DOMAIN_MARGIN_THRESHOLD:
        return score - LOW_DOMAIN_MARGIN_DEMOTION
    return score


def max_similarity(
    vector: Sequence[float], anchors: Sequence[Sequence[float]]
) -> float:
    if not anchors:
        return 0.0
    return max(cosine_similarity(vector, anchor_vector) for anchor_vector in anchors)


def rank_chunks_by_semantic_similarity(
    chunks: Sequence[TextChunk],
    anchors: Sequence[str] = SEMANTIC_ANCHORS,
    embedder: Embedder | None = None,
) -> list[TextChunk]:
    scores = semantic_similarity_scores(chunks, anchors, embedder)
    return [
        chunk
        for _, chunk in sorted(
            enumerate(chunks),
            key=lambda indexed_chunk: (
                -scores[indexed_chunk[0]],
                indexed_chunk[0],
            ),
        )
    ]


T = TypeVar("T")


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[tuple[T, float]]:
    fused_scores: dict[Hashable, float] = {}
    representatives: dict[Hashable, T] = {}
    first_seen: dict[Hashable, int] = {}
    seen_position = 0

    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            item_key = fusion_identity(item)
            if item_key not in representatives:
                representatives[item_key] = item
                first_seen[item_key] = seen_position
                seen_position += 1
            fused_scores[item_key] = fused_scores.get(item_key, 0.0) + (
                1.0 / (k + rank)
            )

    return [
        (representatives[item_key], score)
        for item_key, score in sorted(
            fused_scores.items(),
            key=lambda item_and_score: (
                -item_and_score[1],
                first_seen[item_and_score[0]],
            ),
        )
    ]


def rank_chunks_hybrid(
    chunks: Sequence[TextChunk],
    *,
    embedder: Embedder | None = None,
    anchors: Sequence[str] = SEMANTIC_ANCHORS,
    negative_anchors: Sequence[str] = NEGATIVE_SEMANTIC_ANCHORS,
    semantic_recall_limit: int = DEFAULT_SEMANTIC_RECALL_LIMIT,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[TextChunk]:
    lexical_chunks = list(filter_relevant_chunks(tuple(chunks)))
    lexical_identities = {chunk_identity(chunk) for chunk in lexical_chunks}
    domain_scores = semantic_domain_scores(
        chunks,
        positive_anchors=anchors,
        negative_anchors=negative_anchors,
        embedder=embedder,
    )
    domain_scores_by_identity = {
        chunk_identity(chunk): score for chunk, score in zip(chunks, domain_scores)
    }
    semantic_chunks = semantic_recall_chunks(
        chunks,
        domain_scores,
        lexical_identities=lexical_identities,
        semantic_recall_limit=semantic_recall_limit,
    )
    candidate_pool = union_chunks(lexical_chunks, semantic_chunks)
    lexical_ranking = rank_chunks_by_lexical_score(candidate_pool)
    semantic_ranking = rank_chunks_by_domain_score(
        candidate_pool,
        domain_scores_by_identity=domain_scores_by_identity,
    )
    fused_chunks = reciprocal_rank_fusion(
        [lexical_ranking, semantic_ranking],
        k=rrf_k,
    )

    return rerank_with_negative_domain_demotion(
        fused_chunks,
        domain_scores_by_identity=domain_scores_by_identity,
    )


def semantic_recall_chunks(
    chunks: Sequence[TextChunk],
    domain_scores: Sequence[SemanticDomainScore],
    *,
    lexical_identities: set[tuple[str, int, str]],
    semantic_recall_limit: int,
) -> list[TextChunk]:
    ranked_pairs = sorted(
        zip(chunks, domain_scores),
        key=lambda chunk_and_score: (
            -chunk_and_score[1].domain_score,
            chunk_and_score[0].chunk_index,
        ),
    )
    selected = []
    for chunk, score in ranked_pairs:
        if len(selected) >= semantic_recall_limit:
            break
        if chunk_identity(chunk) in lexical_identities or passes_semantic_recall_gate(
            chunk, score
        ):
            selected.append(chunk)
    return selected


def passes_semantic_recall_gate(chunk: TextChunk, score: SemanticDomainScore) -> bool:
    return (
        score.margin >= STRONG_DOMAIN_MARGIN_THRESHOLD
        or contains_distinctive_it_term(chunk.text)
    )


def contains_distinctive_it_term(text: str) -> bool:
    normalized_text = normalize_for_evidence_match(text)
    return any(
        normalize_for_evidence_match(term) in normalized_text
        for term in DISTINCTIVE_IT_TERMS
    )


def rank_chunks_by_domain_score(
    chunks: Sequence[TextChunk],
    *,
    domain_scores_by_identity: dict[tuple[str, int, str], SemanticDomainScore],
) -> list[TextChunk]:
    return [
        chunk
        for _, chunk in sorted(
            enumerate(chunks),
            key=lambda indexed_chunk: (
                -domain_scores_by_identity[
                    chunk_identity(indexed_chunk[1])
                ].domain_score,
                indexed_chunk[0],
            ),
        )
    ]


def rerank_with_negative_domain_demotion(
    fused_chunks: Sequence[tuple[TextChunk, float]],
    *,
    domain_scores_by_identity: dict[tuple[str, int, str], SemanticDomainScore],
) -> list[TextChunk]:
    return [
        chunk
        for chunk, _ in sorted(
            fused_chunks,
            key=lambda chunk_and_score: (
                -adjusted_fused_score(
                    chunk_and_score[0],
                    chunk_and_score[1],
                    domain_scores_by_identity=domain_scores_by_identity,
                ),
                chunk_and_score[0].chunk_index,
            ),
        )
    ]


def adjusted_fused_score(
    chunk: TextChunk,
    fused_score: float,
    *,
    domain_scores_by_identity: dict[tuple[str, int, str], SemanticDomainScore],
) -> float:
    domain_score = domain_scores_by_identity[chunk_identity(chunk)]
    if (
        domain_score.negative_score >= domain_score.positive_score
        and not contains_distinctive_it_term(chunk.text)
    ):
        return fused_score - NEGATIVE_DOMAIN_FUSED_DEMOTION
    return fused_score


def rank_chunks_by_lexical_score(chunks: Sequence[TextChunk]) -> list[TextChunk]:
    return [
        chunk
        for _, chunk in sorted(
            enumerate(chunks),
            key=lambda indexed_chunk: (
                -keyword_relevance_score(indexed_chunk[1].text),
                indexed_chunk[0],
            ),
        )
    ]


def union_chunks(
    lexical_chunks: Sequence[TextChunk],
    semantic_chunks: Sequence[TextChunk],
) -> list[TextChunk]:
    chunks_by_key: dict[tuple[str, int, str], TextChunk] = {}
    for chunk in [*lexical_chunks, *semantic_chunks]:
        chunks_by_key.setdefault(chunk_identity(chunk), chunk)
    return list(chunks_by_key.values())


def chunk_identity(chunk: TextChunk) -> tuple[str, int, str]:
    source_reference = (
        chunk.source.source_url or chunk.source.source_file or chunk.source.title
    )
    return (chunk.document_sha256, chunk.chunk_index, source_reference)


def fusion_identity(item: object) -> Hashable:
    if isinstance(item, TextChunk):
        return chunk_identity(item)
    if isinstance(item, Hashable):
        return item
    return repr(item)


def encode_texts(embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
    vectors = embedder.encode(texts, normalize_embeddings=True)
    return [[float(value) for value in vector] for vector in vectors]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    denominator = vector_norm(left) * vector_norm(right)
    if denominator == 0:
        return 0.0
    return (
        sum(left_value * right_value for left_value, right_value in zip(left, right))
        / denominator
    )


def vector_norm(vector: Sequence[float]) -> float:
    return sqrt(sum(value * value for value in vector))
