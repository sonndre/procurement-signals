import json
from pathlib import Path

from app.evals.compare import (
    Score,
    compare_analyzer_to_labeled_corpus,
    evaluate_offline,
)
from app.evals.labels import load_labeled_corpus

LABELS_PATH = Path("data/samples/labels/mini_corpus.json")


def test_offline_evaluation_counts_actual_hits_and_explains_errors() -> None:
    keywords, rules = evaluate_offline(LABELS_PATH)
    assert keywords.true_positives == 4
    assert keywords.true_negatives == 1
    assert keywords.precision == 4 / 15
    assert keywords.recall == 4 / 8
    assert rules.true_positives == 7
    assert rules.true_negatives == 11
    assert rules.precision == rules.recall == 7 / 8
    assert "eksempelvik.txt [wrong_buyer]" in rules.false_positives[0]
    assert "private driftspartneren" in rules.false_positives[0]
    assert "provestrand.txt" in rules.false_negatives[0]
    assert "svitsjer" in rules.false_negatives[0]


def test_duplicate_quotes_count_once_and_unknown_quotes_are_errors() -> None:
    document = load_labeled_corpus(LABELS_PATH).documents[0]
    quote = document.positive_signals[0].evidence_quote
    score = Score()
    assert score.precision is score.recall is None
    assert "precision n/a" in score.render("No predictions")
    score.add_document(document, [quote, quote, quote[:-1]])
    assert score.true_positives == 1
    assert score.precision == score.recall == 0.5
    assert "[unmatched]" in score.false_positives[0]


def test_changing_labels_does_not_change_predictions(tmp_path: Path) -> None:
    original = load_labeled_corpus(LABELS_PATH)
    altered = original.model_dump(mode="json")
    document = altered["documents"][0]
    positive = document["positive_signals"].pop(0)
    document["hard_negatives"].append(
        {
            "reason": "negated",
            "evidence_quote": positive["evidence_quote"],
            "rationale": "Deliberate label error in a test copy.",
        }
    )
    labels_path = tmp_path / "altered.json"
    labels_path.write_text(json.dumps(altered), encoding="utf-8")

    _, rules = evaluate_offline(labels_path)
    assert rules.true_positives == 6
    assert len(rules.false_positives) == 2
    assert positive["evidence_quote"] in rules.false_positives[0]


def test_optional_analyzer_comparison_surfaces_hard_negative() -> None:
    quote = "Kommunen skal være ledende på digitalisering og cybersikkerhet."

    def fake_client(prompt: str) -> str:
        if quote not in prompt:
            return json.dumps({"candidates": []})
        return json.dumps({"candidates": [{"evidence_quote": quote}]})

    comparison = compare_analyzer_to_labeled_corpus(LABELS_PATH, client=fake_client)
    assert f"FP data/samples/corpus/testdal.txt [aspirational] {quote}" in comparison
    assert "precision 0.0%" in comparison
