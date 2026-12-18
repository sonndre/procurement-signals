from pathlib import Path

from app.evals.compare import evaluate_offline


def main() -> None:
    keywords, rules = evaluate_offline(Path("data/samples/labels/mini_corpus.json"))
    print("Synthetic Norwegian IT passages, before review. No model calls.")
    print("One vote per document and exact quote. Buyer metadata supplied.")
    print(rules.render("Offline rules"))
    print()
    print(keywords.render("Any recall keyword"))


if __name__ == "__main__":
    main()
