# IT Ticket Assistant

An analyst-facing assistant for the HCLTech Future Ready AI Engineer Hackathon (Intelligent IT Ticket Analysis and Resolution Assistant). For an incoming IT ticket it:

1. redacts PII,
2. predicts category, subcategory and priority with calibrated probabilities,
3. finds similar resolved tickets (BM25 + dense, fused, reranked) and flags likely duplicates,
4. recommends 1-3 resolution paths in which every step cites a retrieved ticket or KB article,
5. assigns High / Medium / Low confidence from calibrated signals, and escalates with clarifying questions when Low.

It analyses and recommends only. A human analyst reviews every output and gives feedback, and nothing is closed or changed automatically. Everything runs on a laptop CPU; the only external dependency is an optional LLM API, and every LLM step has a non-LLM fallback.

![Analyze view](docs/screenshots/analyze_high_p1.png)

## Status of this build

| Part | State |
|---|---|
| Dataset: 1,000 synthetic tickets, 50 KB articles, splits | Built and validated (0 rejects) |
| Backend: redaction, classifier, hybrid retriever, recommender, confidence gate, audit, MTTR, FastAPI | Built, unit- and API-tested (`make test`, 29 tests) |
| React frontend: Queue, Analyze, Search, MTTR tabs | Built and checked in a browser against the live API |
| Evaluation report, 3 worked examples | Generated from real runs: `docs/EVAL_REPORT.md`, `docs/WORKED_EXAMPLES.md` |
| LLM paths (Groq / Gemini via LiteLLM), bge-small, cross-encoder | Implemented, **not run here**: the build machine could not reach Hugging Face or the LLM APIs. The LLM paths are tested with a fake LLM; bge-small and the cross-encoder load automatically when available. |
| Human usefulness and faithfulness scores | Blind scoring sheets ready in `eval/results/`, scores pending |

The numbers in the report were therefore produced with the fallbacks: an LSA encoder instead of bge-small, a trained feature reranker instead of the cross-encoder, and the extractive recommender and summarizer. Run `make index eval` with network access and an API key to regenerate them with the design's models.

## Quick start

Prerequisites: Python 3.11 (3.12 and 3.13 also work), Node 20 LTS or newer, [uv](https://docs.astral.sh/uv/), `make`.

```bash
# CPU-only laptops: install the small CPU build of torch first, or pip pulls the CUDA one
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
make install                 # Python deps + npm install
cp .env.example .env         # add GROQ_API_KEY / GEMINI_API_KEY (optional)

# at 0:15, while Wi-Fi works: cache both Hugging Face models
.venv/bin/python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

make all                     # data -> json -> split -> train -> index -> eval (about 3 minutes)
make api                     # FastAPI on http://localhost:8000  (docs: /docs)
make ui                      # React app on http://localhost:5173
```

Run order, one step at a time: `make data` (raw text) → `make json` (text → JSON) → `make split` → `make train` → `make index` → `make api` → `make ui`. `make sample` writes the 50-ticket hand-off sample for hour 0:45. `cd frontend && npm run mock` runs the UI against `src/mock/analysis.json` with no backend.

Useful switches in `.env`: `LLM_DISABLED=1` forces every fallback (a demo without Wi-Fi), `DENSE_BACKEND=lsa|bge|auto`, `RERANK_BACKEND=features|cross-encoder|auto`.

## Architecture

```mermaid
flowchart LR
  UI[React app :5173] -- POST /analyze --> API[FastAPI :8000]
  API --> R[Redaction] --> C[Classifier<br/>TF-IDF + calibrated LR] --> S[Hybrid retriever<br/>BM25 + dense, RRF, rerank] --> REC[Summarizer + recommender<br/>LLM or extractive, citation check] --> G[Confidence gate]
  G -- analysis JSON --> API
  API --> DB[(SQLite: analyses, feedback)]
  C -.-> M[(models.pkl)]
  S -.-> I[(index.pkl, embeddings.npy, KB)]
  REC -.-> L[LLM via LiteLLM + disk cache]
```

A ticket passes through the stages in order. Dashed lines are reads from stores built offline. Only the summarizer and recommender call the LLM, and the recommender's output is post-checked before the confidence gate sees it.

| Module | Covers | What it does |
|---|---|---|
| `app/redact.py` | Scope | Regex redaction of emails, IPv4, phone numbers and employee IDs before indexing, storage or any LLM call. Restricted tickets show only their title to non-privileged roles. |
| `app/classifier.py` | FR-01 | TF-IDF (word 1-2 + char 3-5 grams) → LogisticRegression → CalibratedClassifierCV; one model per field; C picked on validation; top-weighted terms as the explanation. |
| `app/retriever.py` | FR-02, FR-07 | Metadata pre-filter → BM25 top 50 + dense top 50 → reciprocal rank fusion → same-service boost → rerank top 20. Duplicate flag, match reason, KB search. Tunes fusion weights and the duplicate threshold on validation. |
| `app/summarizer.py` | Dataset, UI | Short (≤ 20 words) and long (3-5 sentences) summaries with the same prompt as dataset conversion; extractive fallback. |
| `app/recommender.py` | FR-03, FR-04 | RAG over the top 5 resolved tickets and top 2 KB articles; JSON output; drops steps citing ids that were not retrieved and grounds every excerpt in its real source; extractive fallback. |
| `app/confidence.py` | FR-05 | High / Medium / Low from category probability, top-1 rerank score and top-3 agreement, plus a second opinion; P1 always needs human review; Low escalates and asks for missing details. Tunes thresholds on validation. |
| `app/db.py` | FR-06, FR-08 | SQLite audit trail (one row per analysis, redacted input only) and linked feedback; CSV export. |
| `app/mttr.py` | FR-09 | Baseline MTTR per category, projected assisted MTTR as a 30/50/70% range, live time-to-recommendation. |
| `app/pipeline.py` | | The `/analyze` pipeline, shared by the API and the evaluation scripts. |
| `app/llm.py` | | LiteLLM wrapper: temperature 0, JSON mode, disk cache keyed by prompt hash, retry once, then the backup provider, then `None`. |

## API

Interactive docs at `http://localhost:8000/docs`.

| Method | Route | Purpose |
|---|---|---|
| POST | `/analyze` | Ticket in → summaries, classification, similar tickets, KB articles, cited recommendation, confidence |
| POST | `/feedback` | `analysis_id` + target (match / recommendation) + verdict: useful / incorrect / unresolved |
| GET | `/tickets` | Search history: `q` plus filters `application`, `category`, `status`, `assignment_group`, `environment`, `date_from`, `date_to` |
| GET | `/mttr` | Baseline vs projected assisted MTTR per category, plus live stats |
| GET | `/audit/export` | CSV of analyses joined with feedback |
| GET | `/health`, `/queue`, `/tickets/{id}`, `/kb/{id}`, `/analyses`, `/eval/summary` | Supporting routes for the UI |
| POST | `/analyses/{id}/resolve` | Stamps `resolved_at` so assisted MTTR can be measured live |

`POST /analyze` takes `{"title", "description", "application"?, "affected_service"?, "environment"?, "role": "analyst" | "privileged", "filters"?}`. The response follows the contract in the design doc (`app/schemas.py`).

## Data

`data/templates.yaml` holds 50 root-cause templates (category, subcategory, service, impact range, error codes, title and symptom phrasings, canonical resolution, KB article), 50 hard negatives (same keywords, different root cause) and 50 vague or general requests. `data/generate.py` writes each ticket as free text with a label sidecar (template, priority, timestamps, planted PII), so labels never depend on parsing. Priority comes from the impact × urgency matrix with exact shares of 10/20/45/25%, and the text carries matching impact and urgency cues. Resolution times are log-normal below the SLA with about 10% breaches. `data/to_json.py` parses the text, adds summaries and validates every record against the Pydantic `Ticket` model. `data/split.py` splits 70/15/15 by time within each priority.

The generator has two backends. `--backend template` (the default, used for this build) is an offline paraphraser. `--backend llm` asks the LLM to rewrite each ticket, 10 per call, and falls back to the template text for any batch that fails. LLM-written text is more varied and will make retrieval harder than the near-ceiling numbers below. The README and the report label the whole dataset as synthetic.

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
| Latency | 40 ms median per analysis on CPU |

The full method, charts, error analysis and limitations are in [`docs/EVAL_REPORT.md`](docs/EVAL_REPORT.md). The three worked examples are in [`docs/WORKED_EXAMPLES.md`](docs/WORKED_EXAMPLES.md). `make eval` regenerates both.

## Assumptions

- All data is synthetic. If the organisers supply tickets, write them in the raw text format and run `data/to_json.py` on them.
- Test tickets play the role of new incoming tickets; train + validation are the searchable history.
- MTTR assistance is modelled as cutting the diagnosis share (assumed 40%) of handling time, only for tickets whose top match is a true duplicate with High or Medium confidence.
- Analysts are non-privileged by default. Restricted tickets show only their title to them, are never cited, and are never sent to the LLM.
- Confidence thresholds are tuned on a small validation set and should be re-tuned on real feedback.

## Trade-offs and changes from the design doc

Deliberate choices and additions, so reviewers can see what differs from the plan:

1. **Fallback models.** Without network access the dense encoder falls back to LSA (TF-IDF → 256-d SVD) and the reranker to a logistic regression over retrieval features, trained on train-split duplicate labels with hard-negative queries up-weighted. `auto` mode uses bge-small and the cross-encoder whenever they load.
2. **Second opinion without an LLM.** The design compares ML and LLM categories. With the LLM off, the second opinion is the category shared by at least 2 of the top 3 retrieved tickets. With the LLM on, the recommender's JSON includes a category, so no extra call is needed.
3. **Extra confidence rules**, each found through the evaluation: a ticket classified *General / Needs triage* is Low; the LSA cosine is scaled by the share of the query that LSA can represent (an off-topic ticket made of unseen words was getting High); a retrieved ticket scoring below 0.35 is never cited, and KB articles are cited only alongside a supporting ticket.
4. **Contract additions.** `recommendation.steps` is kept as the primary path; `paths` (1-3), `support`, `dropped_steps`, `reasons`, `banner` and `human_review_required` were added. `General / Service request` gained a *Needs triage* subcategory.
5. **Audit privacy.** The audit DB stores the redacted ticket text, never the raw text.
6. **Extra evaluation sets.** The template-generated test split is near ceiling for retrieval, so 25 hand-written paraphrase probes and 20 out-of-scope tickets were added. Extra scripts: `eval_redaction.py`, `eval_mttr.py`, `build_report.py`, `worked_examples.py`, `score_usefulness.py`.
7. **Extractive steps are past tense.** In fallback mode a step is the recorded fix copied verbatim ("Revoked the user's refresh tokens…"), as the design specifies; KB steps stay imperative.
8. **React, not Streamlit.** One page with tabs and no router. The UI can be built against `mock/analysis.json` before the API is ready.

## Five-minute demo

1. **Queue tab.** Incoming tickets sorted by predicted priority, then age. Open the top P1: red human-review banner, High confidence, three cited steps, a likely duplicate flagged.
2. Click a source id (`INC-…` or `KB-…`) to show the evidence behind a step. Mark a match *Useful*.
3. **Analyze tab → Load an example → Paraphrased BitLocker prompt.** The wording shares few words with history: BM25 ranks the first true duplicate 2nd, hybrid + rerank puts it 1st (Example 2 in `docs/WORKED_EXAMPLES.md`).
4. **Load an example → Vague ticket.** Low confidence: "Escalate to Service Desk (triage)", asking for the error code, affected users and environment.
5. Switch **Role** to Privileged and re-run a ticket with a restricted match: full evidence appears instead of the title only.
6. **MTTR tab.** Baseline vs projected assisted MTTR with the 30/50/70% toggle, the confidence-by-ticket-type chart, the audit trail, and *Export audit CSV*.

## Repository layout

```
data/        templates.yaml, generate.py, to_json.py, split.py, raw/, tickets.json, splits/, kb/
app/         schemas, config, redact, classifier, retriever, summarizer, recommender, confidence,
             llm, db, mttr, pipeline, api
frontend/    React + Vite + Tailwind + Recharts (src/App.jsx, src/api.js, src/components/)
eval/        eval_*.py, build_report.py, worked_examples.py, paraphrase_probes.json,
             out_of_scope.json, results/
docs/        EVAL_REPORT.md, WORKED_EXAMPLES.md, screenshots/
tests/       pytest suite (redaction, recommender with a fake LLM, confidence, schemas, API)
artifacts/   gitignored: models.pkl, index.pkl, embeddings.npy, reranker.pkl, thresholds.json, app.db
```

## Team ownership (from the design)

| Member | Owns |
|---|---|
| A, data and evaluation | `data/`, `eval/`, `docs/EVAL_REPORT.md` |
| B, classification | `app/classifier.py`, confusion and P1 analysis |
| C, retrieval | `app/retriever.py`, embeddings, hybrid search, rerank |
| D, GenAI and RAG | `app/llm.py`, `summarizer.py`, `recommender.py`, `confidence.py`, `redact.py`, worked examples |
| E, integration | `app/schemas.py`, `config.py`, `db.py`, `mttr.py`, `pipeline.py`, `api.py`, `frontend/`, README |

## Future work

- Re-run the evaluation with bge-small, the cross-encoder and an LLM, and compare against these fallback numbers, starting with hard negatives.
- Collect the human usefulness and faithfulness scores.
- Re-tune confidence thresholds from analyst feedback in the audit DB.
- Swap NumPy search for Chroma or FAISS beyond a few thousand tickets.
- A named-entity model for free-form names, which the PII regex misses.
