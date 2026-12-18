from __future__ import annotations

import argparse
from pathlib import Path

from app.analyze_document import (
    chunk_relevance_score,
    chunks_for_retrieval_mode,
    convert_document,
    preview_text,
    select_chunks_for_analysis,
)
from app.extraction.chunking import chunk_extracted_document
from app.extraction.hybrid_retrieval import SemanticDomainScore, semantic_domain_scores
from app.extraction.local_text import DEFAULT_DOCUMENT_CONVERTER
from app.extraction.models import TextChunk
from app.signals.models import SourceType

DEFAULT_LIMIT = 15
DEFAULT_PREVIEW_LENGTH = 300


def main() -> None:
    args = parse_args()
    extracted_document = convert_document(
        args.path,
        converter=DEFAULT_DOCUMENT_CONVERTER,
        source_type=SourceType.BUDGET,
        buyer=None,
    )
    chunks = list(chunk_extracted_document(extracted_document))
    chunks_for_selection = chunks_for_retrieval_mode(
        chunks,
        retrieval_mode=args.retrieval_mode,
    )
    ranked_chunks = select_chunks_for_analysis(
        chunks_for_selection,
        max_chunks=args.limit,
        filter_text=None,
        retrieval_mode=args.retrieval_mode,
    )
    semantic_scores = semantic_scores_for_output(
        ranked_chunks,
        retrieval_mode=args.retrieval_mode,
    )

    print(
        f"retrieval_mode={args.retrieval_mode} "
        f"ranked_scope={'full document hybrid union' if args.retrieval_mode == 'hybrid' else 'keyword-filtered lexical chunks'} "
        f"total_chunks={len(chunks)} candidate_input_chunks={len(chunks_for_selection)}"
    )

    for rank, chunk in enumerate(ranked_chunks, start=1):
        print(
            f"{rank}. lexical_score={chunk_relevance_score(chunk)} "
            f"positive_semantic={semantic_scores[rank - 1].positive_score} "
            f"negative_semantic={semantic_scores[rank - 1].negative_score} "
            f"domain_score={semantic_scores[rank - 1].domain_score} "
            f"fused_rank={rank if args.retrieval_mode == 'hybrid' else 'n/a'} "
            f"page={chunk.page_number} chunk_index={chunk.chunk_index} "
            f"preview={preview_text(chunk.text, max_length=args.preview_length)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect top-ranked chunks using analyzer relevance scoring.",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Document path to inspect.",
    )
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument(
        "--retrieval-mode",
        choices=("lexical", "hybrid"),
        default="lexical",
    )
    parser.add_argument(
        "--preview-length",
        type=int,
        default=DEFAULT_PREVIEW_LENGTH,
    )
    return parser.parse_args()


def semantic_scores_for_output(
    chunks: list[TextChunk],
    *,
    retrieval_mode: str,
) -> list[FormattedSemanticScore]:
    if retrieval_mode != "hybrid":
        return [
            FormattedSemanticScore(
                positive_score="n/a",
                negative_score="n/a",
                domain_score="n/a",
            )
            for _ in chunks
        ]
    return [format_semantic_score(score) for score in semantic_domain_scores(chunks)]


class FormattedSemanticScore:
    def __init__(
        self,
        *,
        positive_score: str,
        negative_score: str,
        domain_score: str,
    ) -> None:
        self.positive_score = positive_score
        self.negative_score = negative_score
        self.domain_score = domain_score


def format_semantic_score(score: SemanticDomainScore) -> FormattedSemanticScore:
    return FormattedSemanticScore(
        positive_score=f"{score.positive_score:.4f}",
        negative_score=f"{score.negative_score:.4f}",
        domain_score=f"{score.domain_score:.4f}",
    )


if __name__ == "__main__":
    main()
