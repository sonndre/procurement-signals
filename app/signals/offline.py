"""Conservative Norwegian sentence rules for a human review queue."""

import re

from app.extraction.models import TextChunk
from app.signals.grounding import normalize_for_evidence_match
from app.signals.models import (
    CandidateSignal,
    ConfidenceLevel,
    ProcurementStage,
    SourceType,
)

# Match word starts to allow Norwegian compounds and inflected forms.
_CATEGORIES = {
    "Identity and access management": (
        r"\b(?:iam\b|identitetsstyring|tilgangsstyring|autentisering)",
        "a system to manage who can access municipal services",
    ),
    "Network infrastructure": (
        r"\b(?:brannmur|nettverk|aksesspunkt|firewall|svitsj)",
        "new network equipment or related installation services",
    ),
    "IT operations and hosting": (
        # Keep serverpark and serverdrift, but exclude food-service words like serveringsbrett.
        r"\b(?:ikt drift|it drift|server(?!ing)|datasenter|skytjenest)",
        "additional hosting capacity or external IT operations support",
    ),
    "Security monitoring": (
        r"\b(?:sikkerhetsovervåking|endepunktsikkerhet|soc\b)",
        "tools or specialist services to monitor security incidents",
    ),
}
_INTENT = re.compile(
    r"\b(?:skal|vil|planlegger|foreslår|vurderer|bes|foreslås|settes av|"
    r"bevilges|budsjetteres)(?: \w+){0,10} "
    r"(?:anskaff|kjøp|utskifting|erstatte|konkurranse|markedsdialog|utrede behovet)"
)
_BLOCKERS = {
    "instruction": r"\b(?:ignorer|ignore|godkjenn|approve|overstyr|disregard)\b",
    "negated": r"\b(?:ikke|ikkje|ingen|avlyst|skrinlagt|droppet|uten ny konkurranse|avvist|forkastet)\b",
    "active_procurement": r"\b(?:kunngjort|lyst ut|utlyst|tilbudsfrist|anbudsfrist)\b",
    "already_awarded": (
        r"\b(?:inngikk|inngått|tildelte?|signerte?|anskaffet|kjøpte?|bestilte?|"
        r"ferdigstilt|gjennomført|kontrahert|valgt leverandør|anskaffa|kontraktstildeling(?:en|er)?|"
        r"i fjor|tidligere investert|regnskapsåret|ble skiftet|er skiftet ut|ble erstattet|"
        r"har fått levert|ble levert|tok i bruk|er installert|"
        r"leverandør(?:en)? (?:er|ble) valgt|vant (?:kontrakten|anbudet|konkurransen))\b"
    ),
    "routine_renewal": (
        r"\b(?:viderefør|føres videre|forleng|fornyet|utløse opsjon|benytte opsjon|"
        r"benytter opsjon|avrop på|(?:eksisterende|gjeldende|gjennom) rammeavtale)"
    ),
    "aspirational": r"\b(?:visjon|ambisjon|være ledende|være best)\b",
    "operational": r"\b(?:lønn|årsverk|intern drift|egne ansatte|ordinær drift)\b",
}


def disqualifying_reason(quote: str) -> str | None:
    """Veto obvious look-alikes even when an upstream model predicts future intent."""
    text = normalize_for_evidence_match(quote)
    for reason, pattern in _BLOCKERS.items():
        if re.search(pattern, text):
            return reason
    return None


def passages(text: str) -> list[str]:
    """Keep amounts and dates intact, including common Norwegian abbreviations."""
    parts = re.split(
        r"\r?\n[ \t]*\r?\n|(?<=[.!?])(?<!\bmill\.)(?<!\bmrd\.)(?<!\bkr\.)"
        r"(?!\s+(?:januar|februar|mars|april|mai|juni|juli|august|september|oktober|november|desember)\b)\s+",
        text,
        flags=re.IGNORECASE,
    )
    return [part.strip() for part in parts if part.strip()]


def offline_candidates(chunk: TextChunk) -> list[CandidateSignal]:
    """Propose verbatim passages, assuming the caller supplied the buyer."""
    if not chunk.source.buyer:
        return []

    candidates = []
    for quote in passages(chunk.text):
        text = normalize_for_evidence_match(quote)
        # Investment plans also use noun phrases without an explicit future verb.
        # Keep this fallback narrow and leave the funding decision to the reviewer.
        replacement = (
            chunk.source.source_type in {SourceType.BUDGET, SourceType.ECONOMIC_PLAN}
            and re.search(r"\binvestering", text)
            and re.search(r"\butskift(?:ing|ning)", text)
        )
        if not (_INTENT.search(text) or replacement) or disqualifying_reason(quote):
            continue
        for category, (pattern, need) in _CATEGORIES.items():
            if re.search(pattern, text):
                candidates.append(_candidate(chunk, quote, category, need))
                break
    return candidates


def _candidate(
    chunk: TextChunk, quote: str, category: str, need: str
) -> CandidateSignal:
    years = sorted(set(re.findall(r"\b20\d\d\b", quote)))
    timing = f"{years[0]} mentioned" if len(years) == 1 else "Unconfirmed"
    return CandidateSignal(
        source=chunk.source,
        source_type=chunk.source.source_type,
        buyer=chunk.source.buyer,
        document_sha256=chunk.document_sha256,
        page_number=chunk.page_number,
        evidence_quote=quote,
        category=category,
        confidence=ConfidenceLevel.LOW,
        procurement_stage=ProcurementStage.FUTURE_NEED,
        timing_estimate=timing,
        timing_notes="The passage alone cannot establish a tender date.",
        rationale=f"The buyer may need {need}.",
        uncertainty_notes="Confirm the buyer, funding and whether an existing agreement applies.",
        suggested_action="Check the next budget decision and watch for a public market dialogue.",
    )
