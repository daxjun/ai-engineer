# Thin wrapper around run.py, kept for `make <target>` on Linux/macOS.
# On Windows (or anywhere) use the same targets directly:  python run.py <target>
#
#   make            -> python run.py      (build what is missing, check contracts, start API + UI)
#   make rag        -> python run.py rag  (one module: build, evaluate, test)

PYTHON ?= python3
TARGETS := up classification retrieval rag backend frontend \
           install models data sample json split train retrieval-build tune index fixtures \
           eval report examples check test all clean doctor api ui mock dev build-ui

.PHONY: default help $(TARGETS)

default:
	$(PYTHON) run.py $(ARGS)

help:
	@$(PYTHON) run.py --help

$(TARGETS):
	$(PYTHON) run.py $@ $(ARGS)
