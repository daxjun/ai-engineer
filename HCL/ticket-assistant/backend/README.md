# backend/ (member 4)

Runs the pipeline, serves the API, keeps the audit trail and feedback, and reports MTTR (FR-06, FR-08, FR-09). You also own the dataset pipeline in `data/`.

## You own

| File | What it is |
|---|---|
| `pipeline.py` | `analyze()`: redaction → classifier → retriever → RAG → gate. `Resources.load()` (real), `.stub()` (fixtures), `.auto()` (real if built, else stub) |
| `api.py` | FastAPI routes; docs at http://localhost:8000/docs |
| `db.py` | SQLite `analyses` + `feedback` tables (redacted input only), CSV export |
| `mttr.py` | baseline MTTR per category, projected assisted MTTR (30/50/70%), live time-to-recommendation |
| `stubs.py` | `StubClassifier`, `StubRetriever`: replay `core/fixtures/`, import nothing from other modules |
| `make_fixtures.py` | `python run.py fixtures`: re-records `core/fixtures/` and the frontend mock from the real modules |
| `tests/` | stub-mode API tests (always run) and real-model API tests (skip until built) |
| `../data/`, `../eval/eval_mttr.py` | dataset generation, conversion, split; MTTR evaluation |

## Your contract

- The pipeline talks to the modules only through `core/interfaces.py` (`Classifier`, `Retriever`, and the RAG functions), never through their internals.
- The API response is `core.schemas.Analysis`, which the frontend reads. Changing it is a team decision; after one, re-record fixtures so `frontend/src/mock/analysis.json` follows.
- **Artifact you write:** `artifacts/app.db`.

## Work on it alone

```
python run.py backend            # core + backend tests (stub tests need no models)
python run.py api --stub         # the full API on fixtures: no classifier or retriever needed
python run.py api                # real models if built, otherwise stub mode automatically
python run.py dev --stub         # API + UI together on fixtures
```

In stub mode a request is routed to whichever fixture scenario shares the most words with it, so the UI shows High, P1 and Low states. `GET /health` reports `"mode": "stub"` or `"real"`.

## Before you merge

`python run.py check` (contracts) and `python run.py test`. If you change the `Analysis` schema, run `python run.py fixtures` and commit the new fixtures.

## Ideas

- Live MTTR: the API stores `created_at`, `recommended_at` and `resolved_at` per analysis; once analysts mark tickets resolved, `/mttr` can report a measured assisted MTTR next to the projection.
- Feed feedback verdicts back into the confidence-threshold tuning.
