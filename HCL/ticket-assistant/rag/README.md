# rag/ (member 3)

Writes the summaries, the cited resolution recommendation and the confidence verdict (FR-03, FR-04, FR-05). You also own the LLM wrapper (`core/llm.py`) and PII redaction (`core/redact.py`), which live in `core/` because other modules use them.

## You own

| File | What it is |
|---|---|
| `summarizer.py` | short (≤ 20 words) and long (3-5 sentences) summaries; LLM with extractive fallback; same prompt as dataset conversion |
| `recommender.py` | RAG over the top 5 resolved tickets + top 2 KB articles; JSON output; citation post-check; extractive fallback |
| `confidence.py` | signals → High / Medium / Low, P1 human review, escalation with questions; `tune()` |
| `tune_confidence.py` | `python -m rag.tune_confidence`: tunes the gate on validation; the one step that needs every module built |
| `__main__.py` | `python -m rag`: the whole module on the fixture scenarios |
| `tests/` | your tests (a fake LLM is available as the `fake_llm` fixture) |
| `../core/llm.py`, `../core/redact.py` | LLM wrapper, PII redaction |
| `../eval/eval_summary.py`, `../eval/eval_fallback.py`, `../eval/worked_examples.py` | ROUGE, escalation and traceability, worked examples |

## Your contract (core/interfaces.py)

- **Inputs:** `ClassificationResult` (from classification), `list[SimilarTicketResult]` and `list[KBResult]` (from retrieval).
- `summarizer.summarize(title, description) -> core.schemas.Summary`
- `recommender.recommend(title, description, similar, kbs, role) -> RecommendationResult`. Every step's `source_id` must be among the retrieved ids. Restricted tickets are never cited or sent to the LLM for non-privileged roles.
- `confidence.signals(...)` and `confidence.gate(signals, th, text) -> GateResult`. Low must carry an escalation `fallback`; P1 always sets `human_review_required`.
- **Artifacts you write:** `confidence_thresholds.json`, `llm_cache.json`.

## Work on it alone

```
python -m rag                 # summarizer -> recommender -> gate on the 3 recorded scenarios
python -m pytest rag          # your tests, all on fixtures
python run.py rag             # tests + demo, then (once the others are built) tune + RAG evaluations
```

`core/fixtures/scenarios.json` holds real recorded classifier and retriever outputs for three tickets: an SAP SSO duplicate (High), a vendor API outage (P1) and a vague ticket (Low). You can build the whole RAG module before classification or retrieval exist. Use `core.samples.scenarios()` in your own experiments.

With an API key in `.env`, the LLM paths run; without one, the extractive fallbacks run. `LLM_DISABLED=1` forces the fallbacks.

## Before you merge

Run `python run.py check`. The numbers to watch are in `eval/results/fallback.json`: escalation on vague and out-of-scope tickets (100% now), false escalation (1.5%), High correctness (95.5%), traceability (100%), and hard-negative escalation (4 of 9, the weakest).

## Ideas

- Turn the LLM on and score usefulness with the blind sheet (`eval/results/usefulness_sheet.csv`, `python -m eval.score_usefulness`).
- The validation set has only 13 tickets without a true duplicate; tune again once analyst feedback exists.
