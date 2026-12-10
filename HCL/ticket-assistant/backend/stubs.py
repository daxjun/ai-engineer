"""Stand-ins for the classification and retrieval modules. Owner: backend member.

They replay recorded outputs from core/fixtures/ (written by `python run.py
fixtures` from the real pipeline), so the API and the frontend can be built and
demoed before any model is trained, or while another module is being rewritten.
They import nothing from classification/ or retrieval/.

Each fixture scenario is a real ticket with its real classification, retrieval
and KB results. A request is matched to the scenario whose ticket shares the
most words with it, so the UI can show High, Low and P1 states in stub mode:

    sso_duplicate   SAP SSO error after a password reset    -> High confidence
    p1_outage       vendor API calls timing out             -> P1, human review
    vague           "nothing works since morning"           -> Low, escalate
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Optional

import numpy as np

from core.samples import closest_scenario, load_fixture, scenarios


class Scenarios:
    def __init__(self):
        self.items: dict = scenarios()

    def pick(self, text: str) -> dict:
        return closest_scenario(text, self.items)


class StubClassifier:
    """Satisfies core.interfaces.Classifier with recorded predictions."""

    def __init__(self, scenarios: Optional[Scenarios] = None):
        self.scenarios = scenarios or Scenarios()
        self.meta = {"version": "stub-classifier (core/fixtures)"}

    def predict(self, texts: list[str]) -> list[dict]:
        return [copy.deepcopy(self.scenarios.pick(t)["classification"]) for t in texts]


class StubRetriever:
    """Satisfies core.interfaces.Retriever with recorded search results."""

    def __init__(self, scenarios: Optional[Scenarios] = None):
        self.scenarios = scenarios or Scenarios()
        self.docs: list[dict] = load_fixture("sample_tickets.json")
        self.kb_docs: list[dict] = load_fixture("kb_docs.json")
        self.id_to_idx = {d["ticket_id"]: i for i, d in enumerate(self.docs)}
        self.encoder = SimpleNamespace(name="stub-retriever (core/fixtures)")
        self.reranker = None

    def query_info(self, title: str, description: str, application=None, service=None, environment=None,
                   category=None):
        return SimpleNamespace(text=f"{title}\n{description}", title=title, app=application, service=service,
                               env=environment, category=category, errors=set())

    def search(self, q, filters: Optional[dict] = None, k: int = 5, **kw) -> list[dict]:
        hits = copy.deepcopy(self.scenarios.pick(q.text)["similar"])
        if filters:
            hits = [h for h in hits if all(str(h.get(f, "")).lower() == str(v).lower()
                                           for f, v in filters.items() if f in h and v)]
        return hits[:k]

    def search_kb(self, q, similar: list[dict], k: int = 2, **kw) -> list[dict]:
        return copy.deepcopy(self.scenarios.pick(q.text)["kb"])[:k]

    def _mask(self, filters: Optional[dict], exclude) -> np.ndarray:
        m = np.ones(len(self.docs), dtype=bool)
        for i, d in enumerate(self.docs):
            for f, v in (filters or {}).items():
                if v and f in d and str(d[f]).lower() != str(v).lower():
                    m[i] = False
            if exclude and d["ticket_id"] in exclude:
                m[i] = False
        return m
