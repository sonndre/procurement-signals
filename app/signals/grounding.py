import re
import unicodedata
from difflib import SequenceMatcher

from app.signals.models import CandidateSignal

DEFAULT_FUZZY_THRESHOLD = 0.85

# Unlike keyword retrieval, evidence matching must preserve numeric punctuation.
# Extract numbers as units so "2,5", "2.5", "2 500", "-2" and "2 %" stay distinct.
_EVIDENCE_TOKEN = re.compile(
    r"(?:[+\-−][ \t]*)?\d+(?:[.,:/–—-]\d+|[ \u00a0\u202f]\d{3})*(?:[ \t\u00a0]*%)?"
    r"|[^\W_][\w\u0300-\u036f]*"
)
_PROTECTED_STEMS = (
    "aldri",
    "ingen",
    "ikke",
    "ikkje",
    "uten",
    "utan",
    "avlys",
    "avvis",
    "anskaff",
    "kjøp",
    "bestil",
    "inngå",
    "tildel",
    "signer",
    "viderefør",
    "forleng",
    "forny",
    "ferdig",
    "gjennomfør",
    "planl",
    "vurder",
    "foresl",
    "vedt",
    "bevilg",
    "budsjet",
    "million",
    "milliard",
)


class EvidenceGroundingError(ValueError):
    pass


def require_grounded_candidate_signal(
    candidate: CandidateSignal,
    source_text: str,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
) -> CandidateSignal:
    if candidate.evidence_quote is None:
        raise EvidenceGroundingError("evidence_quote is required for grounding")

    grounded_span = locate_grounded_evidence_span(
        candidate.evidence_quote,
        source_text,
        fuzzy_threshold=fuzzy_threshold,
    )
    if grounded_span is None:
        raise EvidenceGroundingError("evidence_quote was not found in source text")
    return candidate.model_copy(update={"evidence_quote": grounded_span})


def evidence_quote_is_grounded(
    evidence_quote: str | None,
    source_text: str,
) -> bool:
    return locate_grounded_evidence_span(evidence_quote, source_text) is not None


def locate_grounded_evidence_span(
    evidence_quote: str | None,
    source_text: str,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
) -> str | None:
    if evidence_quote is None:
        return None

    quote_tokens = tokenize_for_evidence_match(evidence_quote)
    source_tokens = tokenize_source_with_spans(source_text)
    if not quote_tokens or not source_tokens:
        return None

    exact_span = find_exact_token_span(quote_tokens, source_tokens, source_text)
    if exact_span is not None:
        return exact_span

    return find_fuzzy_token_span(
        quote_tokens,
        source_tokens,
        source_text,
        fuzzy_threshold,
    )


def normalize_for_evidence_match(text: str) -> str:
    normalized_text = unicodedata.normalize("NFKC", text).casefold()
    normalized_chars = []
    for character in normalized_text:
        if character.isspace() or unicodedata.category(character).startswith("P"):
            normalized_chars.append(" ")
        else:
            normalized_chars.append(character)
    return " ".join("".join(normalized_chars).split())


def tokenize_for_evidence_match(text: str) -> tuple[str, ...]:
    return tuple(token for token, _, _ in tokenize_source_with_spans(text))


def tokenize_source_with_spans(text: str) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (unicodedata.normalize("NFKC", match[0]).casefold(), match.start(), match.end())
        for match in _EVIDENCE_TOKEN.finditer(text)
    )


def find_exact_token_span(
    quote_tokens: tuple[str, ...],
    source_tokens: tuple[tuple[str, int, int], ...],
    source_text: str,
) -> str | None:
    quote_length = len(quote_tokens)
    source_token_values = tuple(token for token, _, _ in source_tokens)
    for start_index in range(0, len(source_tokens) - quote_length + 1):
        end_index = start_index + quote_length
        if source_token_values[start_index:end_index] == quote_tokens:
            return slice_source_span(
                source_text,
                source_tokens[start_index][1],
                source_tokens[end_index - 1][2],
            )
    return None


def find_fuzzy_token_span(
    quote_tokens: tuple[str, ...],
    source_tokens: tuple[tuple[str, int, int], ...],
    source_text: str,
    fuzzy_threshold: float,
) -> str | None:
    best_ratio = 0.0
    best_span: str | None = None
    quote_text = " ".join(quote_tokens)
    quote_length = len(quote_tokens)

    # Never insert or delete words. One missing "ikke" can reverse the meaning
    # of a sentence even when its overall character similarity is close to 1.
    for start in range(len(source_tokens) - quote_length + 1):
        window = source_tokens[start : start + quote_length]
        if not all(
            expected == actual or _plausible_typo(expected, actual)
            for expected, (actual, _, _) in zip(quote_tokens, window, strict=True)
        ):
            continue
        source_window = " ".join(token for token, _, _ in window)
        ratio = SequenceMatcher(None, quote_text, source_window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_span = slice_source_span(source_text, window[0][1], window[-1][2])

    if best_ratio >= fuzzy_threshold:
        return best_span
    return None


def _plausible_typo(quote: str, source: str) -> bool:
    if not quote.isalpha() or not source.isalpha():
        return False
    if quote.startswith(_PROTECTED_STEMS) or source.startswith(_PROTECTED_STEMS):
        return False
    # Allow accidental doubling of a final letter, e.g. "skall" for "skal".
    if len(source) >= 4 and quote == source + source[-1]:
        return True
    if (
        min(len(quote), len(source)) < 6
        or quote[0] != source[0]
        or quote[-1] != source[-1]
    ):
        return False
    # At most one changed, added or missing character inside a long word.
    blocks = SequenceMatcher(None, quote, source).get_matching_blocks()
    return max(len(quote), len(source)) - sum(block.size for block in blocks) == 1


def slice_source_span(source_text: str, start: int, end: int) -> str:
    while end < len(source_text) and unicodedata.category(source_text[end]).startswith(
        "P"
    ):
        end += 1
    return source_text[start:end]
