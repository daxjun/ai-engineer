# core/ (shared contract)

Everything more than one module depends on. **Change it only as a team**: a change here can break every other member's module. Anything else in your own folder is yours to change.

| File | What it is | Who uses it |
|---|---|---|
| `schemas.py` | The JSON contract: dataset `Ticket`, API request/response (`TicketIn`, `Analysis`, …), LLM output models, the taxonomy | everyone |
| `interfaces.py` | What each module returns (`ClassificationResult`, `SimilarTicketResult`, `KBResult`, `RecommendationResult`, `GateResult`), the `Classifier`/`Retriever` protocols, and checkers | backend, tests, `run.py check` |
| `config.py` | Paths, model names, default thresholds, which artifact each module writes, `artifacts_ready()` | everyone |
| `redact.py` | PII redaction + restricted-ticket masking (owner: RAG) | everyone |
| `text.py` | Sentence splitter, error-code extraction, scope/environment cues | retrieval, RAG, schemas |
| `llm.py` | LiteLLM wrapper: cache, retry, backup provider, `None` on failure (owner: RAG) | RAG, data generation |
| `samples.py`, `fixtures/` | Real recorded module outputs for three scenarios, so modules can be developed alone | RAG, backend stubs, tests |

## Changing the contract

1. Agree the change with whoever consumes the shape (see the table above).
2. Update `interfaces.py` / `schemas.py`, then every module that produces or reads the shape.
3. `python run.py --rebuild --no-serve`, then `python run.py fixtures` to re-record the fixtures and the frontend mock.
4. `python run.py test`, and commit the fixtures with the change.
