# classification/ (member 1)

Predicts category, subcategory and priority for a ticket, with calibrated probabilities and the words that drove the category (FR-01).

## You own

| File | What it is |
|---|---|
| `model.py` | `TicketClassifier` (train, save, load, predict) and `ticket_text()` |
| `__main__.py` | `python -m classification` trains and saves `artifacts/models.pkl` |
| `tests/` | your tests |
| `../eval/eval_classify.py` | macro-F1, confusion matrices, P1 misses, calibration (ECE) |

## Your contract (core/interfaces.py)

- **Input:** redacted `"title\ndescription"` strings. The backend redacts first; `predict()` strips the `[PHONE]`/`[EMAIL]` placeholders itself.
- **Output:** `clf.predict(texts) -> list[ClassificationResult]`. Each result has `category`, `subcategory` and `priority`, each holding `{label, confidence, alternatives}`, plus `top_terms`. `confidence` is a calibrated probability (the confidence gate thresholds it), and `subcategory` must sit under `category` in `core.schemas.TAXONOMY`.
- **Artifact you write:** `artifacts/models.pkl` only.

Anything inside can change: features, model, calibration, hyperparameters, even swapping to another library. Keep `predict()`'s shape and keep probabilities calibrated.

## Work on it alone

```
python run.py classification      # builds the dataset if needed -> train -> evaluate -> your tests
python -m classification          # train only
python -m eval.eval_classify      # evaluate only (eval/results/classify.json, confusion_*.png)
python -m pytest classification   # your tests (a few skip until models.pkl exists)
```

You need only the dataset (`data/splits/`), which ships with the repo. Retrieval, RAG and the backend are not involved.

## Before you merge

`python run.py check` validates your real output against the contract. Watch these numbers in `eval/results/classify.json`: category macro-F1 (0.967 now), P1 recall (15/15, reported as counts), and category ECE (0.103), which the confidence gate relies on.

## Ideas

- Priority is the weakest field (macro-F1 0.739): try impact/urgency cue features, or predict impact and urgency separately and derive priority from the matrix.
- Subcategory probabilities are under-confident (ECE 0.255); isotonic calibration may help once there is more data.
