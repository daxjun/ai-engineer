# IT Ticket Assistant

An analyst-facing assistant for the HCLTech Future Ready AI Engineer Hackathon (Intelligent IT Ticket Analysis and Resolution Assistant). For an incoming IT ticket it:

1. redacts PII,
2. predicts category, subcategory and priority with calibrated probabilities,
3. finds similar resolved tickets (BM25 + dense, fused, reranked) and flags likely duplicates,
4. recommends 1-3 resolution paths in which every step cites a retrieved ticket or KB article,
5. assigns High / Medium / Low confidence from calibrated signals, and escalates with clarifying questions when Low.

It analyses and recommends only. A human analyst reviews every output and gives feedback, and nothing is closed or changed automatically. Everything runs on a laptop CPU, on Windows, Linux or macOS. The only external dependency is an optional LLM API, and every LLM step has a non-LLM fallback.

![Analyze view](docs/screenshots/analyze_high_p1.png)

## Run it

Prerequisites: Python 3.11 or newer and Node.js 20 LTS or newer. [uv](https://docs.astral.sh/uv/) is optional (faster installs).

```
python run.py
```

That one command integrates the whole project. On first run it installs the Python and Node dependencies. Then it builds whatever is missing, module by module: dataset, classification, retrieval, RAG threshold tuning and evaluation (about 3 minutes the first time). It checks that every module's output still matches the shared contract, and starts the API on http://localhost:8000 (docs at `/docs`) and the UI on http://localhost:5173. Ctrl+C stops both.

| Command | What it does |
|---|---|
| `python run.py` | Build what is missing, check contracts, start API + UI |
| `python run.py --rebuild` | Rebuild every module from the dataset up, then start |
| `python run.py --stub` | Start API + UI on recorded fixtures: no models needed |
| `python run.py --no-serve` | Build and check, then stop (what CI runs) |
| `python run.py doctor` | OS, Python, Node, venv, what is built, cached models, LLM keys |
| `python run.py models` | At 0:15, while Wi-Fi works: cache bge-small and the cross-encoder |

On Windows, if `python` is not on PATH, use `py -3.11 run.py`. The runner uses only the Python standard library and finds the project's `.venv` by itself, so you never activate anything. `make` still works on Linux and macOS as a thin wrapper (`make`, `make rag`, …). Put API keys in `.env` (created from `.env.example` on install). Useful switches there: `LLM_DISABLED=1` forces every fallback (a demo without Wi-Fi), `DENSE_BACKEND=lsa|bge|auto`, `RERANK_BACKEND=features|cross-encoder|auto`, `BACKEND_STUB=auto|1|0`.

## Working as a team

The code is split into one folder per member, plus a small shared contract. Each member can build, evaluate, test and demo their module without anyone else's code working.

```
core/            shared contract: schemas, interfaces, config, redaction, text helpers, LLM wrapper, fixtures
classification/  member 1: calibrated TF-IDF + logistic regression classifiers          (FR-01)
retrieval/       member 2: BM25 + dense hybrid search, reranker, duplicate flag, KB     (FR-02, FR-07)
rag/             member 3: summaries, cited recommendations, confidence gate            (FR-03, FR-04, FR-05)
backend/         member 4: pipeline, FastAPI, audit DB, MTTR, stubs                     (FR-06, FR-08, FR-09)
frontend/        member 5: React UI (Queue, Analyze, Search, MTTR)
data/, eval/     shared: dataset generation and the evaluation report
run.py           the one file that integrates and runs everything
```

| Member | Owns | One command for your module | Works before the others are done because |
|---|---|---|---|
| 1. Classification | `classification/`, `eval/eval_classify.py` | `python run.py classification` | needs only the dataset |
| 2. Retrieval | `retrieval/`, `eval/eval_retrieval.py`, paraphrase probes | `python run.py retrieval` | needs only the dataset; tests build a small index from fixtures |
| 3. RAG | `rag/`, `core/llm.py`, `core/redact.py`, `eval/eval_summary.py`, `eval/eval_fallback.py` | `python run.py rag` | runs on recorded classifier/retriever outputs in `core/fixtures/` (`python -m rag`) |
| 4. Backend + data | `backend/`, `data/`, `eval/eval_mttr.py` | `python run.py backend` | stub mode serves the full API from fixtures (`python run.py api --stub`) |
| 5. Frontend + integration | `frontend/`, `run.py`, README, `docs/` | `python run.py frontend` | mock mode needs no backend (`python run.py mock`) |

Each module command builds that module, evaluates it, and runs its own tests (e.g. `python run.py retrieval` builds the index, writes `eval/results/retrieval.json` and runs `retrieval/tests/`). Each folder has a README describing its inputs, outputs and what you may change on your own. The roles are a suggestion; reassign freely.

**Rules that keep the modules independent:**

1. **Talk only through the contract.** `core/interfaces.py` defines what each module returns (`ClassificationResult`, `SimilarTicketResult`, `KBResult`, `RecommendationResult`, `GateResult`). `core/schemas.py` defines the API JSON. Change the inside of your module freely; changing a shape there is a team decision.
2. **Write only your own artifacts.** Classification writes `models.pkl`. Retrieval writes `index.pkl`, `embeddings.npy`, `reranker.pkl` and `retrieval_params.json`. RAG writes `confidence_thresholds.json`. Backend writes `app.db`. Nobody overwrites another member's file.
3. **Develop against fixtures.** `core/fixtures/` holds real recorded outputs of every module for three scenarios: a clean duplicate (High), a P1 outage (human review) and a vague ticket (Low, escalate). After a contract change, re-record them with `python run.py fixtures` and commit them.
4. **Check before you merge.** Run `python run.py <your module>` and then `python run.py check`, which validates every built module's real output against the contract. `python run.py` runs the same check before it starts the app, so a broken interface shows up with the module's name instead of as a crash in the demo. CI runs each module's command and the full integration on Ubuntu and Windows.

One git branch per module works well. Only `core/` changes need everyone's review.

## How the pieces connect

```mermaid
flowchart LR
  UI[frontend :5173] -- POST /analyze --> API[backend.api :8000]
  API --> P[backend.pipeline]
  P --> R[core.redact] --> C[classification<br/>ClassificationResult] --> S[retrieval<br/>SimilarTicketResult, KBResult] --> G[rag: summarizer + recommender<br/>citation check] --> Q[rag: confidence gate<br/>GateResult]
  Q -- Analysis JSON --> API
  API --> DB[(backend.db: analyses, feedback)]
  C -.-> M[(models.pkl)]
  S -.-> I[(index.pkl, embeddings.npy, reranker.pkl)]
  G -.-> L[core.llm: LiteLLM + disk cache]
```

`backend/pipeline.py` is the only place the modules meet. It depends on the interfaces, not on module internals. `Resources.load()` wires in the real models, `Resources.stub()` wires in fixture-backed stand-ins, and `Resources.auto()` (the default) uses the real models when they are built and the stubs otherwise.

| Module | Key files | What it does |
|---|---|---|
| `core` | `schemas.py`, `interfaces.py`, `config.py`, `redact.py`, `text.py`, `llm.py`, `samples.py` | The JSON contract and module interfaces; paths and default thresholds; regex PII redaction (emails, IPv4, phones, employee IDs) before indexing, storage or any LLM call; LiteLLM wrapper (temperature 0, JSON mode, cache, retry once, backup provider, then `None`). |
| `classification` | `model.py` | TF-IDF (word 1-2 + char 3-5 grams) → LogisticRegression → CalibratedClassifierCV; one model per field; C picked on validation; top-weighted terms as the explanation. |
| `retrieval` | `index.py`, `encoders.py`, `rerankers.py`, `build.py` | Metadata pre-filter → BM25 top 50 + dense top 50 → reciprocal rank fusion → same-service boost → rerank top 20; duplicate flag, match reason, KB search; tunes fusion and the duplicate threshold on validation. |
| `rag` | `summarizer.py`, `recommender.py`, `confidence.py`, `tune_confidence.py` | Short/long summaries (same prompt as dataset conversion, extractive fallback); RAG over the top 5 resolved tickets and top 2 KB articles with a citation post-check (extractive fallback); High/Medium/Low gate, P1 human review, escalation with questions. |
| `backend` | `pipeline.py`, `api.py`, `db.py`, `mttr.py`, `stubs.py`, `make_fixtures.py` | Orchestration; FastAPI; SQLite audit trail (redacted input only) and feedback with CSV export; baseline vs projected MTTR; stub mode; fixture recording. |
| `frontend` | `src/App.jsx`, `src/api.js`, `src/components/` | React + Vite + Tailwind + Recharts; `npm run mock` runs on `src/mock/analysis.json`. |

## API

Interactive docs at `http://localhost:8000/docs`.

| Method | Route | Purpose |
|---|---|---|
| POST | `/analyze` | Ticket in → summaries, classification, similar tickets, KB articles, cited recommendation, confidence |
| POST | `/feedback` | `analysis_id` + target (match / recommendation) + verdict: useful / incorrect / unresolved |
| GET | `/tickets` | Search history: `q` plus filters `application`, `category`, `status`, `assignment_group`, `environment`, `date_from`, `date_to` |
| GET | `/mttr` | Baseline vs projected assisted MTTR per category, plus live stats |
| GET | `/audit/export` | CSV of analyses joined with feedback |
| GET | `/health`, `/queue`, `/tickets/{id}`, `/kb/{id}`, `/analyses`, `/eval/summary` | Supporting routes for the UI; `/health` reports real or stub mode |
| POST | `/analyses/{id}/resolve` | Stamps `resolved_at` so assisted MTTR can be measured live |

`POST /analyze` takes `{"title", "description", "application"?, "affected_service"?, "environment"?, "role": "analyst" | "privileged", "filters"?}`. The response follows `core/schemas.py` (`Analysis`).

## All run.py targets

| Target | What it does |
|---|---|
| `up` (default) | Integrate and run (see above) |
| `classification`, `retrieval`, `rag`, `backend`, `frontend` | One member's module: build, evaluate, test |
| `install` | `.venv` (Python 3.11 via uv, or `venv` + `pip`), CPU torch, `requirements.txt`, `npm ci`, `.env`. `--no-ml` skips torch and sentence-transformers; `--gpu` keeps pip's default torch. |
| `data`, `json`, `split`, `sample` | Raw text tickets → validated JSON → 70/15/15 time split; `sample` writes the 50-ticket hand-off sample |
| `train`, `retrieval-build`, `tune`, `index` | Classifiers; retrieval layer; confidence thresholds; `index` = `retrieval-build` + `tune` |
| `fixtures` | Re-record `core/fixtures/` (and the frontend mock) from the real modules |
| `eval`, `report`, `examples` | Every metric, `docs/EVAL_REPORT.md`, `docs/WORKED_EXAMPLES.md` |
| `check`, `test` | Contract check on the real modules; every test (module tests, contracts, portability) |
| `api`, `ui`, `dev`, `mock`, `build-ui` | Servers: API, UI, both, UI on mock data, production UI build. `--stub` serves fixtures. |
| `all`, `clean`, `doctor`, `models` | Full rebuild + evaluation; delete artifacts; environment report; cache HF models |

Several targets run in order: `python run.py data json split train`.

## Status of this build

| Part | State |
|---|---|
| Dataset: 1,000 synthetic tickets, 50 KB articles, splits | Built and validated (0 rejects) |
| Modules and their tests | 60 tests: core 9, classification 3, retrieval 5, RAG 17, backend 7, integration and portability 19 |
| Module independence | Verified on a clean copy: RAG and backend run with nothing built; with retrieval's code deliberately broken, RAG, backend (stub API), classification and core still pass; retrieval and classification each build alone; building module by module gives byte-identical results to a full build. |
| React frontend | Built and checked in a browser against the live API |
| Evaluation report, 3 worked examples | Generated from real runs: `docs/EVAL_REPORT.md`, `docs/WORKED_EXAMPLES.md` |
| Windows and Linux | Stdlib-only runner, explicit UTF-8 for every file, no shell-specific commands. Verified on Linux, including a clean install, build and test run under a non-UTF-8 locale. Windows is covered by the CI workflow (Ubuntu + Windows), which has not been run yet. |
| LLM paths, bge-small, cross-encoder | Implemented, **not run here**: the build machine could not reach Hugging Face or the LLM APIs. The LLM paths are tested with a fake LLM; bge-small and the cross-encoder load automatically when available. |
| Human usefulness and faithfulness scores | Blind scoring sheets ready in `eval/results/`, scores pending |

The numbers below were produced with the fallbacks: an LSA encoder instead of bge-small, a trained feature reranker instead of the cross-encoder, and the extractive recommender and summarizer. Run `python run.py models` with network access and add an API key, then `python run.py --rebuild` regenerates them with the design's models.

## Data

`data/templates.yaml` holds 50 root-cause templates, 50 hard negatives (same keywords, different root cause) and 50 vague or general requests. `data/generate.py` writes each ticket as free text with a label sidecar, so labels never depend on parsing. Priority comes from the impact × urgency matrix with exact shares of 10/20/45/25%, and the text carries matching impact and urgency cues. `data/to_json.py` parses the text, adds summaries and validates every record against `core.schemas.Ticket`. `data/split.py` splits 70/15/15 by time within each priority. `--backend llm` asks the LLM to rewrite each ticket (10 per call), with the offline template text as fallback; LLM-written text is more varied and will make retrieval harder. The whole dataset is synthetic.

## Evaluation (test split, fallback backends)

| Dimension | Result |
|---|---|
| Classification macro-F1 (category / subcategory / priority) | 0.967 / 0.959 / 0.739; all 15 P1 recalled, 5 false P1 |
| Duplicate retrieval, hybrid + rerank | Recall@5 0.992, MRR@5 0.977; on 25 hand-written paraphrases MRR@5 0.888 vs 0.855 for BM25 |
| Duplicate flag precision | 92% |
| Escalation on vague / general + out-of-scope tickets | 100% (28 tickets); false escalation on normal tickets 1.5% |
| High confidence correctness | Top match is a true duplicate in 95.5% of High verdicts |
| Hard negatives escalated | 4 of 9: the weakest result, and the cross-encoder's job |
| Steps citing a retrieved source | 100% |
| PII redaction recall on planted PII | 245 / 245 |
| Projected MTTR | 16.1 h → 12.3-14.5 h (a projection, not a measurement) |
| Latency | about 40 ms median per analysis on CPU |

Method, charts, error analysis and limitations: [`docs/EVAL_REPORT.md`](docs/EVAL_REPORT.md). Worked examples: [`docs/WORKED_EXAMPLES.md`](docs/WORKED_EXAMPLES.md). `python run.py eval` regenerates both.

## Assumptions

- All data is synthetic. If the organisers supply tickets, write them in the raw text format and run `data/to_json.py` on them.
- Test tickets play the role of new incoming tickets; train + validation are the searchable history.
- MTTR assistance is modelled as cutting the diagnosis share (assumed 40%) of handling time, only for tickets whose top match is a true duplicate with High or Medium confidence.
- Analysts are non-privileged by default. Restricted tickets show only their title to them, are never cited, and are never sent to the LLM.
- Confidence thresholds are tuned on a small validation set and should be re-tuned on real feedback.

## Trade-offs and changes from the design doc

1. **Fallback models.** Without network access the dense encoder falls back to LSA (TF-IDF → 256-d SVD) and the reranker to a logistic regression over retrieval features, trained on train-split duplicate labels with hard-negative queries up-weighted. `auto` mode uses bge-small and the cross-encoder whenever they load.
2. **Second opinion without an LLM.** With the LLM off, the second opinion is the category shared by at least 2 of the top 3 retrieved tickets. With the LLM on, the recommender's JSON includes a category, so no extra call is needed.
3. **Extra confidence rules**, each found through the evaluation: a ticket classified *General / Needs triage* is Low; the LSA cosine is scaled by the share of the query LSA can represent; a retrieved ticket scoring below 0.35 is never cited, and KB articles are cited only alongside a supporting ticket.
4. **Contract additions.** `recommendation.steps` is kept as the primary path; `paths` (1-3), `support`, `dropped_steps`, `reasons`, `banner` and `human_review_required` were added. `General / Service request` gained a *Needs triage* subcategory.
5. **Module boundaries.** The design's single `app/` folder became one package per member behind `core/interfaces.py`. Thresholds are split by owner (`retrieval_params.json`, `confidence_thresholds.json`). Confidence tuning starts from the design's starting values every time, so it does not depend on an earlier run.
6. **Audit privacy.** The audit DB stores the redacted ticket text, never the raw text.
7. **Extra evaluation sets.** 25 hand-written paraphrase probes and 20 out-of-scope tickets, because the template-generated test split is near ceiling for retrieval.
8. **Extractive steps are past tense.** In fallback mode a step is the recorded fix copied verbatim, as the design specifies; KB steps stay imperative.

## Five-minute demo

0. `python run.py`, then open http://localhost:5173.
1. **Queue tab.** Incoming tickets sorted by predicted priority, then age. Open the top P1: red human-review banner, High confidence, three cited steps, a likely duplicate flagged.
2. Click a source id (`INC-…` or `KB-…`) to show the evidence behind a step. Mark a match *Useful*.
3. **Analyze tab → Load an example → Paraphrased BitLocker prompt.** BM25 ranks the first true duplicate 2nd, hybrid + rerank puts it 1st (Example 2 in `docs/WORKED_EXAMPLES.md`).
4. **Load an example → Vague ticket.** Low confidence: "Escalate to Service Desk (triage)", asking for the error code, affected users and environment.
5. Switch **Role** to Privileged and re-run a ticket with a restricted match: full evidence appears instead of the title only.
6. **MTTR tab.** Baseline vs projected assisted MTTR with the 30/50/70% toggle, the confidence-by-ticket-type chart, the audit trail, and *Export audit CSV*.

## Repository layout

```
run.py           the one entry point (stdlib only); Makefile wraps it
core/            schemas.py, interfaces.py, config.py, redact.py, text.py, llm.py, samples.py, fixtures/, tests/
classification/  model.py, __main__.py, tests/, README.md
retrieval/       index.py, encoders.py, rerankers.py, build.py, __main__.py, tests/, README.md
rag/             summarizer.py, recommender.py, confidence.py, tune_confidence.py, __main__.py, tests/, README.md
backend/         pipeline.py, api.py, db.py, mttr.py, stubs.py, make_fixtures.py, tests/, README.md
frontend/        React + Vite + Tailwind + Recharts, README.md
data/            templates.yaml, generate.py, to_json.py, split.py, raw/, tickets.json, splits/, kb/
eval/            eval_*.py, build_report.py, worked_examples.py, paraphrase_probes.json, out_of_scope.json, results/
tests/           integration: contracts, portability, schemas and dataset
docs/            EVAL_REPORT.md, WORKED_EXAMPLES.md, screenshots/
.github/         CI: each module, then the integrated build, on Ubuntu and Windows
artifacts/       gitignored build outputs (each file written by one module, see core/config.py)
```

## Future work

- Re-run the evaluation with bge-small, the cross-encoder and an LLM, starting with hard negatives.
- Push to GitHub so CI runs the full build on Windows; expect the same numbers, at most a last-decimal difference from the BLAS library.
- Collect the human usefulness and faithfulness scores.
- Re-tune confidence thresholds from analyst feedback in the audit DB.
- Swap NumPy search for Chroma or FAISS beyond a few thousand tickets.
- A named-entity model for free-form names, which the PII regex misses.
