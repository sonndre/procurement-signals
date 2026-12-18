"""Passage-level evaluation before any human review."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.evals.labels import CorpusDocumentLabel, load_labeled_corpus
from app.extraction.chunking import chunk_extracted_document
from app.extraction.keywords import filter_relevant_chunks, keyword_matches
from app.extraction.local_text import extract_local_document
from app.extraction.models import TextChunk
from app.signals.llm_analyzer import analyze_chunks
from app.signals.offline import offline_candidates, passages


@dataclass
class Score:
    true_positives: int = 0
    true_negatives: int = 0
    false_positives: list[str] = field(default_factory=list)
    false_negatives: list[str] = field(default_factory=list)

    def add_document(
        self, document: CorpusDocumentLabel, predictions: Iterable[str]
    ) -> None:
        # Duplicate predictions from overlapping chunks count once per document.
        hits = set(predictions)
        positives = {label.evidence_quote for label in document.positive_signals}
        negatives = {label.evidence_quote: label for label in document.hard_negatives}
        self.true_positives += len(positives & hits)
        self.true_negatives += len(negatives.keys() - hits)
        for quote in sorted(hits - positives):
            reason = (
                negatives[quote].reason.value if quote in negatives else "unmatched"
            )
            self.false_positives.append(f"{document.corpus_file} [{reason}] {quote}")
        for quote in sorted(positives - hits):
            self.false_negatives.append(f"{document.corpus_file} {quote}")

    @property
    def precision(self) -> float | None:
        predictions = self.true_positives + len(self.false_positives)
        return self.true_positives / predictions if predictions else None

    @property
    def recall(self) -> float | None:
        positives = self.true_positives + len(self.false_negatives)
        return self.true_positives / positives if positives else None

    def render(self, name: str) -> str:
        precision = "n/a" if self.precision is None else f"{self.precision:.1%}"
        recall = "n/a" if self.recall is None else f"{self.recall:.1%}"
        return "\n".join(
            [
                f"{name}   TP {self.true_positives}   FP {len(self.false_positives)}"
                f"   FN {len(self.false_negatives)}   TN {self.true_negatives}"
                f"   precision {precision}   recall {recall}",
                *(f"  FP {line}" for line in self.false_positives),
                *(f"  FN {line}" for line in self.false_negatives),
            ]
        )


def _chunks(document: CorpusDocumentLabel, root: Path) -> tuple[TextChunk, ...]:
    source = document.source
    extracted = extract_local_document(
        root / document.corpus_file,
        title=source.title,
        source_type=source.source_type,
        buyer=source.buyer,
    )
    return chunk_extracted_document(extracted)


def evaluate_offline(
    labels_path: Path | str, repository_root: Path = Path(".")
) -> tuple[Score, Score]:
    """Score the recall filter used alone, then the review queue's offline rules."""
    corpus = load_labeled_corpus(labels_path, repository_root)
    keywords = Score()
    rules = Score()
    for document in corpus.documents:
        chunks = _chunks(document, repository_root)
        keywords.add_document(
            document,
            (p for chunk in chunks for p in passages(chunk.text) if keyword_matches(p)),
        )
        rules.add_document(
            document,
            (
                c.evidence_quote or ""
                for chunk in chunks
                for c in offline_candidates(chunk)
            ),
        )
    return keywords, rules


def compare_analyzer_to_labeled_corpus(
    labels_path: Path | str,
    *,
    client: Any,
    repository_root: Path | str = Path("."),
) -> str:
    """Separate diagnostic for an explicitly supplied analyzer client."""
    corpus = load_labeled_corpus(labels_path, repository_root)
    score = Score()
    for document in corpus.documents:
        chunks = filter_relevant_chunks(_chunks(document, Path(repository_root)))
        candidates = analyze_chunks(chunks, client=client)
        score.add_document(document, (c.evidence_quote or "" for c in candidates))
    return score.render("Analyzer") + "\n"
