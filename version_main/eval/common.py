"""Shared loaders for the evaluation scripts. Owner: A.

All numbers come from the held-out test split. Train + validation form the
search index; test tickets play the role of new incoming tickets.
"""
from __future__ import annotations

import json
from pathlib import Path

from app import config

RESULTS = config.EVAL_RESULTS
RESULTS.mkdir(parents=True, exist_ok=True)
OOS_JSON = Path(__file__).resolve().parent / "out_of_scope.json"

KIND_LABEL = {
    "variant": "Normal (has duplicates)",
    "hard_negative": "Hard negative",
    "general": "Vague / general request",
    "out_of_scope": "Out of scope (hand-written)",
}


def load_split(name: str) -> list[dict]:
    return json.loads((config.SPLITS / f"{name}.json").read_text())


def labels() -> dict:
    return {l["ticket_id"]: l for l in json.loads(config.LABELS_JSON.read_text())}


def out_of_scope() -> list[dict]:
    return json.loads(OOS_JSON.read_text())


def write_json(name: str, obj) -> Path:
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def read_json(name: str):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def backends() -> dict:
    """Which models produced these numbers (bge/cross-encoder/LLM vs fallbacks)."""
    from app import llm
    from app.pipeline import Resources

    r = Resources.load()
    return {**r.versions(), "llm_available": llm.available()}
