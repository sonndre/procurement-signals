# Procurement Signals

Which municipal IT plans deserve a supplier’s attention? This Python CLI finds possible purchases in Norwegian documents, checks the evidence on the cited page and turns **only explicitly approved items** into a short Markdown report.

**På norsk** · Verktøyet finner mulige IT-anskaffelser i kommunale planer. Du får se sitatet og teksten rundt, og vurderer selv hvem som skal kjøpe, om behovet fortsatt er åpent og hva som bør følges opp.

[Read the fictional budget](examples/fjordvik.pdf) · [See the one-item report](examples/report.md) · [Inspect the workflow](docs/workflow.md)

## What six municipal budgets revealed in June 2026

An earlier run ranked budget passages by weighted keywords. Extraction from the top passages produced **41 raw candidates**, including duplicates. Bodø yielded 13, Bergen 9, Lillestrøm 7, Kristiansand 6, Trondheim 6 and Stange 0.

For **nine selected cases**, the reviewer checked the quote, timing, amounts and surrounding context in the source PDFs, then searched TED and manually checked Doffin.

| Municipal source | What the budget said | What the June review found |
| --- | --- | --- |
| [Bodø, p. 144](https://bodo.kommune.no/_f/p1/ie3c008f4-ed12-484d-ae41-8c106e254d57/kommunedirektorens-forslag-til-budsjett-2026-og-ok-plan-26-29-tekstformat.pdf#page=144) | The current IT operations agreement could run until 9 January 2029. The proposal said tender preparations needed to start by 1 January 2027. | The searches found a 2021 notice tied to the existing agreement. They found no matching competition for its replacement. |
| [Kristiansand, PDF p. 74](https://www.kristiansand.kommune.no/contentassets/712daaa8832d482180d6d7cfd9ef1c38/okonomiplan-2026-2029---kristiansand-kommune.pdf#page=74) (printed p. 69) | The plan called for replacing wireless access points and a firewall in 2027. | The searches found no matching notice. The equipment plan warranted monitoring. |
| [Bergen, p. 573](https://www.bergen.kommune.no/api/rest/filer/V69301062#page=573) | Bergen proposed moving most core router spending into 2026. | The project had already started in October 2025. The spending shift was weak evidence of a new buying opportunity. |

A search can miss a notice. These selected cases establish neither lead time nor accuracy. The [June review](docs/workflow.md#june-2026-municipal-review) used a different extraction process from the deterministic offline demo below.

## Try the fictional demo in a minute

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

## Offline rules on 20 synthetic passages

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
