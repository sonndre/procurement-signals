# Reviewing municipal IT plans

A network supplier has limited time to follow up on possible projects. A school firewall proposal may justify checking the next budget vote. A contract signed last month, a standing licence extension or another municipality’s investment should stay out of that buyer’s watchlist.

## June 2026 municipal review

The [municipal findings](../README.md#what-six-municipal-budgets-revealed-in-june-2026) summarise an earlier research run. The pipeline ranked chunks by weighted lexical score, extracted candidates from the top chunks and located each quote in the PDF to recover its page. The review selected nine cases for closer inspection, including checks against TED and manual Doffin searches. Repeated budget lines could describe a single project. All seven Lillestrøm candidates were set aside during curation because cost changes and broad allocations gave too little evidence of a new purchase.

The budget for [Bergen’s debt collection system, p. 575](https://www.bergen.kommune.no/api/rest/filer/V69301062#page=575) said the existing contract did not cover a cloud upgrade and the city would need to run a competition. The June search found a related prior information notice on Doffin (2026-107097). A supplier could follow that notice directly.

Search results describe what the reviewer found in June. Coverage and timing can vary, and the nine cases were selected for follow-up. The offline commands below use fictional inputs and do not reproduce that run or contact notice services.

## Local review

Run commands from the repository root after [setup](../README.md). This second example uses a short, fictional text file.

```sh
uv run --offline --locked python -m app review data/samples/sample_strategy.txt --buyer "Eksempel kommune" --source-type strategy_doc --date 2026-01-15
```

For your own authorised input use a PDF with a text layer, or UTF-8 TXT or Markdown. Keep private files outside the checkout or under `data/raw/`. Supply the buyer and source type yourself. Options include `--title`, `--date` for the source date and `--out` for the parent of a new review directory.

| Step | What the code checks | What can still go wrong |
| --- | --- | --- |
| [Extract](../app/extraction/local_text.py) | The file hash and text come from the same bytes. PDF pages count from 1, including blank pages. Text uses form feeds as page breaks. | Printed numbers can differ. Scans need OCR elsewhere. Columns and tables can lose their order. |
| [Chunk](../app/extraction/chunking.py) | Each chunk is a contiguous slice of one page, capped at 1,200 characters. | A need split over pages or chunks can be missed. |
| [Propose](../app/signals/offline.py) | A Norwegian planning cue and a supported IT term must co-occur. Budget and plan documents also allow an investment in equipment replacement. Rules veto common signs of awards, continuation, negation and internal operations. | Word patterns miss paraphrases and can assign a third party’s project to the supplied buyer. |
| [Verify](../app/signals/review.py) | Check source metadata, SHA-256, page, unique verbatim passage of at least five words, completeness and eligible stage. Block known objections even when the proposed stage says future need. | The sentence splitter is heuristic. A later sentence may cancel a plan. A pasted instruction is untrusted data. |
| [Review](../app/__main__.py) | Read the quote and context. Type `approve <why it matters>`, `reject <reason>` or `skip`. A missing reason cannot approve. Empty input and EOF skip. | A person must check the actual buyer, decision status, existing agreements, funding and recent tender notices. |
| [Report](../app/reports/renderer.py) | The CLI checks the file hash again and binds each approval to the full candidate before rendering. Only approved rows appear. | The reviewer’s approval note is visible in the report. Keep it factual and free of private material. |

The run folder contains `candidates.json` (source, method, ordered IDs and proposals), `decisions.json` (candidate ID, UTC time, action and reason) and `approved.json`. A report is created only if an approval survives verification. The ID hashes the serialised candidate, so changing timing or suggested action also invalidates the decision. These local files provide traceability. They do not authenticate a reviewer or prevent file tampering. Start a fresh run to revise a decision.

## Measuring the queue

The [evaluation](../app/evals/compare.py) compares two ways to select passages before review. One flags any recall keyword. The other uses the same offline rules as the CLI. For both, the unit is a document and an exact quote, counted once even if overlapping chunks repeat it. The labels cover every passage. Repeated or missing labels fail validation.

Precision divides true positives by all predicted positives. Recall divides true positives by all labelled positives. An empty denominator yields `n/a`. A false positive costs analyst time and can mislead a supplier. A missed passage costs a potential lead. The [error cases](../tests/test_labeled_corpus_comparison.py) illustrate both. This comparison does not score buyer extraction, timing, financial value or an LLM. The rules and examples were developed together.

A useful next experiment would freeze the rules, label complete unseen budgets independently and record reviewer time per useful lead. Compare leads with later procurement notices before claiming early warning. Separately test whether suppliers actually use a second report.

## Optional paths and trust boundaries

```sh
uv run --offline --locked python -m app.analyze_document examples/fjordvik.pdf --source-type budget --buyer "Fjordvik kommune"
```

This command previews lexical ranking. The review CLI does not require this step. The optional hybrid ranker needs the `hybrid` extra and a locally cached embedding model. The offline demo reads neither.

The optional model path in [analyze_document](../app/analyze_document.py) requires an explicit `--live`, buyer, model and credentials. It can cost money and sends selected text with buyer, document type, date and page to the configured endpoint. Only use authorised, non-sensitive data. The default cap is ten selected chunks per run. The [prompt](../prompts/candidate_signal_extraction.md) separates instructions from document data. The [matcher](../app/signals/grounding.py) can locate minor typos and substitutes the source span. This is a heuristic. Model output cannot supply approval or page metadata.

To review an existing candidate file, add `--candidates PATH` to the local review command with the same input path, buyer, source type, title and date used for extraction. Review one source at a time. Mismatches are blocked. The CLI reads the source you supply, never a path chosen by a model.

[Ingestion clients](../app/ingestion/) and [corroboration](../app/signals/corroboration.py) are separate experiments. Running a fetcher accesses external services. TED title matching examines a single result page and provides no guarantee of Doffin coverage. Corroboration groups similar claims and can increase a heuristic confidence level. Neither path approves an item. The public test suite uses mocks. The uv offline flag controls package downloads only.

## Data and authorship

The [PDF](../examples/fjordvik.pdf), [report](../examples/report.md), [sample texts and labels](../data/samples/) are fictional project examples. The report uses illustrative decisions. The [mock response](../data/samples/llm_responses/candidate_signal_response.json) simulates a typo and a fabricated quote for a contract test. Real public body names and URLs in client configuration or mocked tests are references only. The repository contains no downloaded municipal plans or provider transcripts.

Keep source rights, privacy and retention in mind before processing new documents. Never commit credentials, private inputs or run directories. A link to a public source does not establish permission to redistribute its contents.
