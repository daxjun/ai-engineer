# Run order: make data -> json -> split -> train -> index -> api (port 8000) -> ui (port 5173)
# `make all` runs the whole offline build plus the evaluation.

PY := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

.PHONY: help install data sample json split train index api ui eval report examples test all clean

help:
	@echo "make install | data | json | split | train | index | api | ui | eval | test | all"

install:
	[ -d .venv ] || uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -r requirements.txt
	cd frontend && npm install

data:            ## raw text tickets + label sidecar + KB articles
	$(PY) data/generate.py

sample:          ## the 50-ticket hand-off sample for hour 0:45
	$(PY) data/generate.py --limit 50 && $(PY) data/to_json.py && $(PY) data/split.py

json:            ## text -> validated JSON with summaries
	$(PY) data/to_json.py

split:           ## 70/15/15 by time within each priority
	$(PY) data/split.py

train:           ## calibrated classifiers (category, subcategory, priority)
	$(PY) -m app.classifier

index:           ## search index, fusion weights, reranker, duplicate + confidence thresholds
	$(PY) -m app.retriever
	$(PY) -m app.confidence

api:
	$(PY) -m uvicorn app.api:app --port 8000 --reload

ui:
	cd frontend && npm run dev

eval:            ## every metric in the report, on the held-out test split
	$(PY) -m eval.eval_classify
	$(PY) -m eval.eval_retrieval
	$(PY) -m eval.eval_summary
	$(PY) -m eval.eval_fallback
	$(PY) -m eval.eval_redaction
	$(PY) -m eval.eval_mttr
	$(PY) -m eval.build_report
	$(PY) -m eval.worked_examples

report:
	$(PY) -m eval.build_report

examples:
	$(PY) -m eval.worked_examples

test:
	$(PY) -m pytest -q tests

all: data json split train index eval

clean:
	rm -f artifacts/*.pkl artifacts/*.npy artifacts/thresholds.json artifacts/app.db
