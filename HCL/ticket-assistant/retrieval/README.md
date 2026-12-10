# retrieval/ (member 2)

Finds similar historical tickets, flags likely duplicates, explains each match, and finds the relevant KB articles (FR-02, FR-07).

Pipeline: metadata pre-filter → BM25 top 50 + dense top 50 → reciprocal rank fusion → same-service boost → rerank top 20.

## You own

| File | What it is |
|---|---|
| `index.py` | `Retriever` (build, save, load, `query_info`, `search`, `search_kb`), tokenizer, reranker features, `load_kb()` |
| `encoders.py` | bge-small-en-v1.5 when it loads, otherwise LSA (TF-IDF → SVD) |
| `rerankers.py` | ms-marco cross-encoder when it loads, otherwise a feature-based logistic regression |
| `build.py` | `python -m retrieval`: train-only index → tune fusion on val → train reranker → tune duplicate threshold → serving index |
| `tests/` | your tests |
| `../eval/eval_retrieval.py`, `../eval/paraphrase_probes.json` | Recall@5, MRR@5, hard negatives, duplicate-flag precision, paraphrase probes |

## Your contract (core/interfaces.py)

- `r.query_info(title, description, application=None, service=None, environment=None, category=None)` returns an object the backend passes back to you untouched. Keep `.service` and `.errors` on it: the backend logs them.
- `r.search(q, filters=None, k=5, th=None, exclude=None) -> list[SimilarTicketResult]`, best first, with `score` (0..1) as the rerank score. The duplicate flag and the confidence gate use that score, so if you change its scale, RAG must re-tune.
- `r.search_kb(q, similar, k=2) -> list[KBResult]`
- **Artifacts you write:** `index.pkl`, `embeddings.npy`, `reranker.pkl`, `retrieval_params.json` (fusion weights, service boost, duplicate threshold).

## Work on it alone

```
python run.py retrieval          # builds the dataset if needed -> build index -> evaluate -> your tests
python -m retrieval              # build only
python -m eval.eval_retrieval    # evaluate only (eval/results/retrieval.json, retrieval_methods.png)
python -m pytest retrieval       # your tests: most build a small index from core/fixtures, in about a second
```

No classifier is needed: the reranker uses retrieval features only.

## Before you merge

Run `python run.py check`. If the top match for a fixture scenario changes on purpose, re-record the fixtures with `python run.py fixtures` (it needs the classifier built too) and commit them, so RAG and the backend keep developing against current outputs.

## Ideas

- Run `python run.py models`, then rebuild: bge-small and the cross-encoder load automatically. The first thing to measure is hard negatives (`hard_negative_in_top5`, and the confidence evaluation's hard-negative escalation, 4 of 9 now).
- The template-generated test split is near ceiling; judge changes on `probe_mrr@5` (0.888 now vs BM25 0.855).
