from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from app.signals.models import ConfidenceLevel, ProcurementStage, SourceDocument

NonEmptyString = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class HardNegativeReason(StrEnum):
    ALREADY_AWARDED = "already_awarded"
    NEGATED = "negated"
    INSTRUCTION = "instruction"
    WRONG_BUYER = "wrong_buyer"
    ASPIRATIONAL = "aspirational"
    OPERATIONAL = "operational"
    OUT_OF_VERTICAL = "out_of_vertical"
    ROUTINE_RENEWAL = "routine_renewal"


class LabelModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )


class PositiveSignalLabel(LabelModel):
    buyer: NonEmptyString
    category: NonEmptyString
    evidence_quote: NonEmptyString
    confidence: ConfidenceLevel
    suggested_action: NonEmptyString
    rationale: NonEmptyString
    timing_estimate: NonEmptyString | None = None
    procurement_stage: ProcurementStage


class HardNegativeLabel(LabelModel):
    evidence_quote: NonEmptyString
    reason: HardNegativeReason
    rationale: NonEmptyString


class CorpusDocumentLabel(LabelModel):
    source: SourceDocument
    corpus_file: NonEmptyString
    positive_signals: tuple[PositiveSignalLabel, ...] = ()
    hard_negatives: tuple[HardNegativeLabel, ...] = ()

    @model_validator(mode="after")
    def require_at_least_one_label(self) -> CorpusDocumentLabel:
        if not self.positive_signals and not self.hard_negatives:
            raise ValueError("corpus document must have at least one label")
        return self


class LabeledCorpus(LabelModel):
    documents: tuple[CorpusDocumentLabel, ...]

    @model_validator(mode="after")
    def require_documents(self) -> LabeledCorpus:
        if not self.documents:
            raise ValueError("labeled corpus must include at least one document")
        if len({doc.corpus_file for doc in self.documents}) != len(self.documents):
            raise ValueError("a corpus file cannot be counted twice")
        return self


def load_labeled_corpus(
    labels_path: Path | str,
    repository_root: Path | str = Path("."),
) -> LabeledCorpus:
    path = Path(labels_path)
    raw_labels = json.loads(path.read_text(encoding="utf-8"))
    corpus = LabeledCorpus.model_validate(raw_labels)
    validate_labeled_corpus(corpus, Path(repository_root))
    return corpus


def validate_labeled_corpus(
    corpus: LabeledCorpus,
    repository_root: Path,
) -> None:
    for document in corpus.documents:
        corpus_text = (repository_root / document.corpus_file).read_text(
            encoding="utf-8"
        )
        # Each non-empty line represents one annotated passage. Fuzzy matching
        # here could silently change ground truth when a single word is edited.
        lines = [line.strip() for line in corpus_text.splitlines() if line.strip()]
        quotes = iter_evidence_quotes(document)
        if len(set(quotes)) != len(quotes) or sorted(lines) != sorted(quotes):
            raise ValueError(
                f"expected one exact label per unique passage: {document.corpus_file}"
            )
        if any(p.buyer != document.source.buyer for p in document.positive_signals):
            raise ValueError(f"inconsistent positive buyer: {document.corpus_file}")


def iter_evidence_quotes(document: CorpusDocumentLabel) -> tuple[str, ...]:
    positive_quotes = tuple(
        positive_signal.evidence_quote for positive_signal in document.positive_signals
    )
    hard_negative_quotes = tuple(
        hard_negative.evidence_quote for hard_negative in document.hard_negatives
    )
    return positive_quotes + hard_negative_quotes
