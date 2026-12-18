# Procurement Signals

Which municipal IT plans deserve a supplier’s attention? This Python CLI finds possible purchases in Norwegian documents, checks the evidence on the cited page and turns **only explicitly approved items** into a short Markdown report.

**På norsk** · Verktøyet finner mulige IT-anskaffelser i kommunale planer. Du får se sitatet og teksten rundt, og vurderer selv hvem som skal kjøpe, om behovet fortsatt er åpent og hva som bør følges opp.

[Read the fictional budget](examples/fjordvik.pdf) · [See the one-item report](examples/report.md) · [Inspect the workflow](docs/workflow.md)

## Try it in a minute

From the repository root with Python 3.12 and uv, install the locked dependencies once. Setup may need internet access. The demo then works offline without credentials, models or services.

```sh
uv sync --locked
uv run --offline --locked python -m app demo
```

The fictional Fjordvik budget has three pages. Page 1 describes a signed contract and a licence extension. The rules screen out both. Read the next two quotes at the prompts and enter one decision per line. To reproduce the example report, use these illustrative decisions.

```text
approve The schools need more capacity. Check the December vote before committing sales time.
reject The neighbouring municipality is the buyer.
```

| Page | Evidence | Review judgment |
| --- | --- | --- |
| 2 | Kommunen planlegger å anskaffe nye brannmurer til skolene i 2028. | Monitor the funding decision. The year is tentative. |
| 3 | Nabokommunen planlegger å anskaffe nye brannmurer til rådhuset i 2028. | Reject for Fjordvik. The quote is genuine but the buyer is wrong. |

Each run saves candidates, decisions and approvals in a fresh `runs/review-…/` folder. The approval note appears in `report.md`. Press Enter to skip. With no approvals, the CLI writes no report.

## How often does it get the passage right?

```sh
uv run --offline --locked python -m app.evals
```

These are **development checks on 20 synthetic passages** in four fictional documents, before review. Each method gets the same buyer metadata. A hit requires the right document and exact passage. The [labels](data/samples/labels/mini_corpus.json) contain eight positives and twelve negatives.

| Method | True positives | False positives | Missed | True negatives | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any retrieval keyword | 4 | 11 | 4 | 1 | 26.7% | 50.0% |
| [Offline rules](app/signals/offline.py) | 7 | 1 | 1 | 11 | 87.5% | 87.5% |

The rules mistake a supplier’s own server purchase for municipal demand and miss funding for network switches phrased with “løyver”. The evaluation prints each error. This small hand-built set cannot establish accuracy on unseen budgets, lead time, model quality or commercial demand.

## Run the checks

```sh
uv run --offline --locked python -m pytest -q
uv run --offline --locked ruff check .
uv run --offline --locked ruff format --check .
```

[Workflow and limits](docs/workflow.md) covers local files, evidence checks, optional integrations and data handling. The PDF needs a text layer. Tables, split sentences and changes in later decisions can defeat the rules. A reviewer still needs to check current notices and funding.

AI coding assistants helped develop and review the code, tests, synthetic examples and documentation. The demo uses deterministic rules.
