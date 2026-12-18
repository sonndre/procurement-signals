from app.extraction.models import TextChunk
from app.signals.grounding import normalize_for_evidence_match

RECALL_KEYWORDS = (
    "anskaffelse",
    "anskaffe",
    "anbud",
    "budsjett",
    "cybersikkerhet",
    "digital infrastruktur",
    "digitalisering",
    "fagsystem",
    "fornyelse",
    "identitetsstyring",
    "iam",
    "informasjonssikkerhet",
    "konkurranse",
    "nytt system",
    "nytt fagsystem",
    "økonomiplan",
    "rammeavtale",
    "skytjeneste",
    "systembytte",
    "tilgangsstyring",
    "utrede behovet",
    "velferdsteknologi",
)

PROCUREMENT_CONTEXT_KEYWORD_WEIGHTS = {
    "anskaffelse": 2,
    "anskaffe": 2,
    "anskaffes": 2,
    "anbud": 2,
    "avtale": 2,
    "driftsavtale": 2,
    "fornyelse": 2,
    "innføre": 2,
    "innføring": 2,
    "investering": 2,
    "konkurranse": 2,
    "modernisering": 2,
    "planlagt": 2,
    "rammeavtale": 2,
    "systembytte": 2,
    "utskifting": 2,
    "utrede behovet": 2,
}

IT_INFRASTRUCTURE_KEYWORD_WEIGHTS = {
    "access point": 5,
    "aksesspunkt": 5,
    "azure": 4,
    "brannmur": 5,
    "datasenter": 4,
    "endepunkt": 4,
    "endpoint": 4,
    "firewall": 5,
    "iam": 5,
    "identitetsstyring": 5,
    "ikt-drift": 5,
    "infrastruktur": 4,
    "mdm": 4,
    "microsoft 365": 4,
    "nettverk": 4,
    "network": 4,
    "router": 4,
    "ruter": 4,
    "server": 4,
    "switch": 4,
    "tilgangsstyring": 5,
    "uem": 4,
}

DESCRIPTIVE_INFRASTRUCTURE_SCORE_CAP = 2
ACTION_ONLY_SCORE_CAP = 2


def keyword_matches(
    text: str,
    keywords: tuple[str, ...] = RECALL_KEYWORDS,
) -> tuple[str, ...]:
    normalized_text = normalize_for_evidence_match(text)
    return tuple(
        keyword
        for keyword in keywords
        if normalize_for_evidence_match(keyword) in normalized_text
    )


def keyword_relevance_score(text: str) -> int:
    normalized_text = normalize_for_evidence_match(text)
    generic_score = len(keyword_matches(text))
    context_matches = weighted_matches(
        normalized_text,
        PROCUREMENT_CONTEXT_KEYWORD_WEIGHTS,
    )
    infrastructure_matches = weighted_matches(
        normalized_text,
        IT_INFRASTRUCTURE_KEYWORD_WEIGHTS,
    )
    context_score = score_procurement_context_matches(
        context_matches,
        has_infrastructure_context=bool(infrastructure_matches),
    )
    infrastructure_score = score_infrastructure_matches(
        infrastructure_matches,
        has_procurement_context=context_score > 0,
    )

    return generic_score + context_score + infrastructure_score


def filter_relevant_chunks(
    chunks: tuple[TextChunk, ...],
    keywords: tuple[str, ...] = RECALL_KEYWORDS,
) -> tuple[TextChunk, ...]:
    return tuple(chunk for chunk in chunks if keyword_matches(chunk.text, keywords))


def weighted_matches(
    normalized_text: str,
    weighted_keywords: dict[str, int],
) -> tuple[tuple[str, int], ...]:
    return tuple(
        (keyword, weight)
        for keyword, weight in weighted_keywords.items()
        if normalize_for_evidence_match(keyword) in normalized_text
    )


def score_procurement_context_matches(
    context_matches: tuple[tuple[str, int], ...],
    *,
    has_infrastructure_context: bool,
) -> int:
    context_score = sum(weight for _, weight in context_matches)
    if has_infrastructure_context:
        return context_score
    return min(context_score, ACTION_ONLY_SCORE_CAP)


def score_infrastructure_matches(
    infrastructure_matches: tuple[tuple[str, int], ...],
    *,
    has_procurement_context: bool,
) -> int:
    if has_procurement_context:
        return sum(weight for _, weight in infrastructure_matches)
    return min(
        len(infrastructure_matches),
        DESCRIPTIVE_INFRASTRUCTURE_SCORE_CAP,
    )
