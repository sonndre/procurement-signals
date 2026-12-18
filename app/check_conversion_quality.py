from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.extraction.conversion_quality import assess_conversion_quality


def main() -> None:
    args = parse_args()
    report = assess_conversion_quality(args.path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Surface local document conversion quality observations.",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Document to convert and inspect.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
