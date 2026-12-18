import pytest

from app.signals.grounding import locate_grounded_evidence_span


@pytest.mark.parametrize(
    ("claimed", "actual"),
    [
        ("2,5", "25"),
        ("2,5", "2.5"),
        ("2,5", "2 5"),
        ("2,5", "-2,5"),
        ("2", "2 %"),
        ("250", "250 000"),
        ("2 millioner", "2 milliarder"),
        ("2028", "2026"),
        ("2028", "2028–2029"),
    ],
)
def test_number_changes_are_rejected_even_with_high_similarity(
    claimed: str, actual: str
) -> None:
    template = "I forslaget om anskaffelse av brannmurer står det {} i tabellen."
    assert (
        locate_grounded_evidence_span(template.format(claimed), template.format(actual))
        is None
    )


@pytest.mark.parametrize(
    ("claimed", "actual"),
    [
        ("skal kjøpe", "skal ikke kjøpe"),
        ("skal ikkje kjøpe", "skal kjøpe"),
        ("skal kjøpe", "kan kjøpe"),
        ("vil kjøpe", "ville kjøpe"),
        ("skal kjøpe", "kjøpte"),
        ("skal anskaffe", "har anskaffet"),
        ("planlegger å kjøpe", "planla å kjøpe"),
        ("bestiller", "bestilte"),
    ],
)
def test_quote_correction_cannot_change_asserted_intent(
    claimed: str, actual: str
) -> None:
    template = "Kommunen {} nye brannmurer og nettverksutstyr i 2028."
    assert (
        locate_grounded_evidence_span(template.format(claimed), template.format(actual))
        is None
    )


def test_typo_recovery_preserves_the_actual_numeric_and_text_span() -> None:
    source = "Budsjett. Vi foreslår 2,5 mill. til\ntilgangsstyring i 2028. Neste punkt."
    claim = "vi foreslår 2,5 mill til tilgansstyring i 2028"
    assert locate_grounded_evidence_span(claim, source) == (
        "Vi foreslår 2,5 mill. til\ntilgangsstyring i 2028."
    )


def test_exact_negative_evidence_can_be_traced_separately_from_intent() -> None:
    quote = "Kommunen skal ikke kjøpe ny brannmur i 2027."
    assert locate_grounded_evidence_span(quote, quote) == quote
