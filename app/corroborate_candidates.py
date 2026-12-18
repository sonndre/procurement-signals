from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.signals.corroboration import (
    corroborate_candidate_signals,
    corroborated_output_payload,
    load_candidates_from_files,
    write_corroborated_output,
)

DEFAULT_OUTPUT_PATH = Path("data/processed/corroborated_signals.json")


def main() -> None:
    args = parse_args()
    candidates = load_candidates_from_files(args.inputs)
    corroborated_signals = corroborate_candidate_signals(candidates)
    write_corroborated_output(corroborated_signals, args.output)
    print(
        json.dumps(
            corroborated_output_payload(corroborated_signals),
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Corroborate existing candidate signal JSON files offline.",
    )
    parser.add_argument(
        "inputs",
        type=Path,
        nargs="+",
        help="Candidate JSON files with a top-level candidates list.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for corroborated signals.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
