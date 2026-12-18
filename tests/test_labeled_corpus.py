from pathlib import Path

import pytest
from pydantic import ValidationError

from app.evals.labels import (
    CorpusDocumentLabel,
    HardNegativeReason,
    LabeledCorpus,
    load_labeled_corpus,
    validate_labeled_corpus,
)

LABELS_PATH = Path("data/samples/labels/mini_corpus.json")


def test_corpus_covers_every_rejection_type_and_names_buyers() -> None:
    corpus = load_labeled_corpus(LABELS_PATH)
    assert len(corpus.documents) == 4
    reasons = {n.reason for d in corpus.documents for n in d.hard_negatives}
    assert reasons == set(HardNegativeReason)
    assert all(
        d.source.buyer and d.source.source_file == d.corpus_file
        for d in corpus.documents
    )
    assert all(p.timing_estimate for d in corpus.documents for p in d.positive_signals)


def test_empty_and_duplicate_documents_are_rejected() -> None:
    document = load_labeled_corpus(LABELS_PATH).documents[0]
    with pytest.raises(ValidationError, match="at least one document"):
        LabeledCorpus(documents=())
    with pytest.raises(ValidationError, match="counted twice"):
        LabeledCorpus(documents=(document, document))
    with pytest.raises(ValidationError, match="at least one label"):
        CorpusDocumentLabel(source=document.source, corpus_file=document.corpus_file)


def test_labels_must_be_exact_and_exhaustive(tmp_path: Path) -> None:
    document = load_labeled_corpus(LABELS_PATH).documents[0]
    corpus = LabeledCorpus(documents=(document,))
    original = Path(document.corpus_file).read_text(encoding="utf-8")
    copy = tmp_path / document.corpus_file
    copy.parent.mkdir(parents=True)
    for changed in (
        original.replace("2,4", "2,5"),
        original + "\nEn ny linje uten merking.",
        original + "\n" + document.positive_signals[0].evidence_quote,
    ):
        copy.write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match="exact label"):
            validate_labeled_corpus(corpus, tmp_path)
