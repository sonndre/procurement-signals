from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import httpx

from app.extraction.chunking import chunk_extracted_document
from app.extraction.hybrid_retrieval import Embedder, rank_chunks_hybrid
from app.extraction.keywords import filter_relevant_chunks, keyword_relevance_score
from app.extraction.local_text import (
    DEFAULT_DOCUMENT_CONVERTER,
    TEXT_SUFFIXES,
    DocumentConverter,
    extract_local_document,
)
from app.extraction.models import ExtractedDocument, TextChunk
from app.signals.llm_analyzer import (
    PROMPT_PATH,
    analyze_chunks,
    deduplicate_candidate_signals,
)
from app.signals.models import CandidateSignal, SourceType

SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}
DEFAULT_OUTPUT_PATH = Path("data/processed/candidate_signals.json")
DEFAULT_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MAX_CHUNKS = 10
DEFAULT_MAX_OUTPUT_TOKENS = 4000
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})
RETRIEVAL_MODES = ("lexical", "hybrid")


class OpenAICompatibleChatClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        api_url: str,
        *,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        timeout_seconds: float = 180,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.api_url = normalize_chat_completions_url(api_url)
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds

    def complete(self, prompt: str) -> str:
        try:
            response = httpx.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                },
                timeout=self.timeout_seconds,
            )
        except httpx.TimeoutException:
            raise RuntimeError(
                f"LLM API request timed out after {self.timeout_seconds:g} seconds"
            ) from None
        except httpx.RequestError:
            raise RuntimeError("LLM API request failed before response") from None

        raise_for_api_status(response)
        payload = parse_json_response(response)
        return extract_chat_completion_content(payload)


def main() -> None:
    args = parse_args()
    source_type = SourceType(args.source_type)
    document_paths = collect_document_paths(args.path)
    if len(document_paths) > 1 and (args.date or args.title):
        raise SystemExit("--date and --title require a single input document.")
    converter = DEFAULT_DOCUMENT_CONVERTER
    all_chunks = []

    for document_path in document_paths:
        extracted_document = convert_document(
            document_path,
            converter=converter,
            source_type=source_type,
            buyer=args.buyer,
            title=args.title,
            document_date=args.date,
        )
        chunks = chunk_extracted_document(extracted_document)
        all_chunks.extend(chunks)

    total_relevant_chunks = len(filter_relevant_chunks(tuple(all_chunks)))
    chunks_for_selection = chunks_for_retrieval_mode(
        all_chunks,
        retrieval_mode=args.retrieval_mode,
    )
    relevant_chunks = select_chunks_for_analysis(
        chunks_for_selection,
        max_chunks=args.max_chunks,
        filter_text=args.filter_text,
        retrieval_mode=args.retrieval_mode,
    )

    print(
        json.dumps(
            {
                "documents": [path.as_posix() for path in document_paths],
                "retrieval_mode": args.retrieval_mode,
                "total_chunks": len(all_chunks),
                "relevant_chunks": len(relevant_chunks),
                "total_relevant_chunks": total_relevant_chunks,
                "selected_chunk_count": len(relevant_chunks),
                "selected_chunks": [
                    format_selected_chunk_summary(chunk) for chunk in relevant_chunks
                ],
                "live": args.live,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if not args.live:
        print(
            "Local preview only. --live sends selected text and buyer metadata to the configured provider."
        )
        return

    output_path = Path(args.output)
    if output_path.exists():
        raise SystemExit(
            "Output already exists. Choose a fresh --output path before using --live."
        )
    client = build_live_client(args)
    candidates = analyze_relevant_chunks(
        relevant_chunks,
        client=client,
        strict_llm_errors=args.strict_llm_errors,
    )
    write_candidate_output(candidates, output_path)
    print(
        json.dumps(
            {"candidate_count": len(candidates), "output": output_path.as_posix()}
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local extraction, chunking, filtering, and optional live LLM analysis.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "path", type=Path, help="Document file or directory to analyze."
    )
    parser.add_argument(
        "--source-type",
        choices=[source_type.value for source_type in SourceType],
        default=SourceType.OTHER.value,
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send selected text to the configured model provider. Charges may apply.",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--title", help="Source title for a single document.")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="Document date YYYY-MM-DD."
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("LLM_API_URL", DEFAULT_API_URL),
    )
    parser.add_argument("--model", default=os.getenv("LLM_MODEL"))
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=DEFAULT_MAX_CHUNKS,
        help="Maximum chunks across the whole run (default: %(default)s).",
    )
    parser.add_argument("--filter-text", default=None)
    parser.add_argument(
        "--retrieval-mode",
        choices=RETRIEVAL_MODES,
        default="lexical",
        help="Chunk retrieval mode. Lexical is the current default and fallback.",
    )
    parser.add_argument(
        "--buyer",
        default=None,
        help="Known buyer for all documents in this run. Required with --live.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS))),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=float(os.getenv("LLM_TIMEOUT_SECONDS", "180")),
    )
    parser.add_argument(
        "--strict-llm-errors",
        action="store_true",
        help="Fail on the first LLM/provider error instead of skipping that chunk.",
    )
    args = parser.parse_args()
    if args.max_chunks <= 0:
        parser.error("--max-chunks must be positive")
    if args.live and not (args.buyer or "").strip():
        parser.error("--live requires --buyer for subsequent local review")
    return args


def convert_document(
    document_path: Path,
    *,
    converter: DocumentConverter,
    source_type: SourceType,
    buyer: str | None,
    title: str | None = None,
    document_date: date | None = None,
) -> ExtractedDocument:
    return extract_local_document(
        document_path,
        converter=converter,
        title=title,
        document_date=document_date,
        source_type=source_type,
        buyer=buyer,
    )


def collect_document_paths(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"unsupported document type: {path.suffix}")
        return [path]

    if not path.is_dir():
        raise FileNotFoundError(path)

    return sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES
    )


def build_live_client(args: argparse.Namespace) -> OpenAICompatibleChatClient:
    api_key = os.getenv("LLM_API_KEY")
    # Never forward an OpenAI credential to a custom endpoint by accident.
    if not api_key and normalize_chat_completions_url(args.api_url) == DEFAULT_API_URL:
        api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set LLM_API_KEY before using --live. The default OpenAI endpoint also accepts OPENAI_API_KEY."
        )
    if not args.model:
        raise RuntimeError("Set LLM_MODEL or pass --model before using --live.")
    return OpenAICompatibleChatClient(
        api_key=api_key,
        model=args.model,
        api_url=args.api_url,
        max_tokens=args.max_output_tokens,
        timeout_seconds=args.timeout_seconds,
    )


def select_chunks_for_analysis(
    chunks: list[TextChunk],
    *,
    max_chunks: int | None,
    filter_text: str | None,
    retrieval_mode: str = "lexical",
    embedder: Embedder | None = None,
) -> list[TextChunk]:
    selected_chunks = filter_chunks_by_text(chunks, filter_text)
    if retrieval_mode == "lexical":
        return rank_chunks_by_relevance(selected_chunks)[:max_chunks]
    if retrieval_mode == "hybrid":
        return rank_chunks_hybrid(selected_chunks, embedder=embedder)[:max_chunks]
    raise ValueError(f"unsupported retrieval mode: {retrieval_mode}")


def chunks_for_retrieval_mode(
    chunks: list[TextChunk],
    *,
    retrieval_mode: str,
) -> list[TextChunk]:
    if retrieval_mode == "lexical":
        return list(filter_relevant_chunks(tuple(chunks)))
    if retrieval_mode == "hybrid":
        return list(chunks)
    raise ValueError(f"unsupported retrieval mode: {retrieval_mode}")


def filter_chunks_by_text(
    chunks: list[TextChunk], filter_text: str | None
) -> list[TextChunk]:
    if filter_text is None:
        return list(chunks)
    normalized_filter = filter_text.casefold()
    return [chunk for chunk in chunks if normalized_filter in chunk.text.casefold()]


def rank_chunks_by_relevance(chunks: list[TextChunk]) -> list[TextChunk]:
    indexed_chunks = enumerate(chunks)
    return [
        chunk
        for _, chunk in sorted(
            indexed_chunks,
            key=lambda indexed_chunk: (
                -chunk_relevance_score(indexed_chunk[1]),
                indexed_chunk[0],
            ),
        )
    ]


def chunk_relevance_score(chunk: TextChunk) -> int:
    return keyword_relevance_score(chunk.text)


def format_selected_chunk_summary(chunk: TextChunk) -> dict:
    return {
        "source": chunk.source.title,
        "page_number": chunk.page_number,
        "chunk_index": chunk.chunk_index,
        "relevance_score": chunk_relevance_score(chunk),
        "preview": preview_text(chunk.text),
    }


def preview_text(text: str, *, max_length: int = 60) -> str:
    printable = "".join(ch if ch.isprintable() else " " for ch in text)
    compact = " ".join(printable.split())
    if len(compact) <= max_length:
        return compact
    return f"{compact[: max_length - 1]}…"


def analyze_relevant_chunks(
    chunks: list[TextChunk],
    *,
    client: OpenAICompatibleChatClient,
    strict_llm_errors: bool,
) -> list[CandidateSignal]:
    candidates: list[CandidateSignal] = []
    failed_chunks = 0
    total_chunks = len(chunks)

    for position, chunk in enumerate(chunks, start=1):
        try:
            candidates.extend(analyze_chunks([chunk], client=client))
        except (RuntimeError, ValueError) as error:
            failed_chunks += 1
            # Provider errors and validation exceptions may echo sensitive payloads.
            message = (
                f"chunk {position}/{total_chunks} failed "
                f"(page={chunk.page_number}, chunk_index={chunk.chunk_index}, "
                f"error={type(error).__name__})"
            )
            if strict_llm_errors:
                raise RuntimeError(message) from None
            print(
                json.dumps(
                    {"warning": "llm_chunk_failed", "message": message},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )

    if failed_chunks:
        print(
            json.dumps(
                {
                    "warning": "llm_chunk_failures",
                    "failed_chunks": failed_chunks,
                    "total_chunks": total_chunks,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
    return deduplicate_candidate_signals(candidates)


def normalize_chat_completions_url(api_url: str) -> str:
    normalized_url = api_url.rstrip("/")
    if normalized_url.endswith("/chat/completions"):
        return normalized_url
    return f"{normalized_url}/chat/completions"


def parse_json_response(response: httpx.Response) -> dict:
    try:
        payload = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise RuntimeError("LLM API returned a non-JSON response") from None

    if not isinstance(payload, dict):
        raise RuntimeError("LLM API returned JSON that was not an object")
    return payload


def extract_chat_completion_content(payload: dict) -> str:
    if "error" in payload:
        raise RuntimeError("LLM API returned an error payload")

    try:
        choice = payload["choices"][0]
        finish_reason = choice.get("finish_reason")
        if finish_reason_is_truncated(finish_reason):
            raise RuntimeError(
                f"LLM response was truncated with finish_reason={finish_reason}"
            )
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError, AttributeError):
        raise RuntimeError(
            "LLM response did not contain chat completion content"
        ) from None

    if not isinstance(content, str):
        raise RuntimeError("LLM response content was not text")
    return content


def finish_reason_is_truncated(finish_reason: object) -> bool:
    if not isinstance(finish_reason, str):
        return False
    return finish_reason.casefold() in TRUNCATED_FINISH_REASONS


def raise_for_api_status(response: httpx.Response) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError:
        raise RuntimeError(
            f"LLM API request failed with HTTP {response.status_code}"
        ) from None


def write_candidate_output(
    candidates: list[CandidateSignal],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "candidates": [candidate.model_dump(mode="json") for candidate in candidates]
    }
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
