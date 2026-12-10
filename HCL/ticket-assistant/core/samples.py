"""Load the recorded samples in core/fixtures/ (shared).

The fixtures are real outputs of each module for three scenario tickets,
recorded by `python run.py fixtures`. A member can develop against them without
the other modules being built:

    from core.samples import scenarios
    sc = scenarios()["sso_duplicate"]
    sc["ticket"]          {"title", "description"}
    sc["classification"]  ClassificationResult      (what classification returns)
    sc["similar"]         list[SimilarTicketResult] (what retrieval returns, top 20)
    sc["kb"]              list[KBResult]            (what retrieval returns for the KB)

Other files: sample_tickets.json (every ticket the scenarios reference),
kb_docs.json (their KB articles), analysis_example.json (a full /analyze response).
"""
from __future__ import annotations

import json
import re

from core import config

SCENARIO_NAMES = ("sso_duplicate", "p1_outage", "vague")
_WORD = re.compile(r"[a-z0-9]+")


def load_fixture(name: str):
    path = config.FIXTURES / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python run.py fixtures` once the pipeline is built, "
                                "or restore it from the repository")
    return json.loads(path.read_text(encoding="utf-8"))


def scenarios() -> dict:
    return load_fixture("scenarios.json")


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


def closest_scenario(text: str, items: dict | None = None) -> dict:
    """The scenario whose ticket shares the most words with `text` (used by the backend stubs)."""
    items = items or scenarios()
    q = _words(text)
    return max(items.values(), key=lambda s: len(q & _words(s["ticket"]["title"] + " " + s["ticket"]["description"])))
