"""Shared loaders for the evaluation scripts. Owner: shared (evaluation).

All numbers come from the held-out test split. Train + validation form the
search index; test tickets play the role of new incoming tickets.
"""
from __future__ import annotations

import json
from pathlib import Path

from core import config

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
    return json.loads((config.SPLITS / f"{name}.json").read_text(encoding="utf-8"))


def labels() -> dict:
    return {l["ticket_id"]: l for l in json.loads(config.LABELS_JSON.read_text(encoding="utf-8"))}


def out_of_scope() -> list[dict]:
    return json.loads(OOS_JSON.read_text(encoding="utf-8"))


def write_json(name: str, obj) -> Path:
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8", newline="\n")
    return p


def read_json(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def backends() -> dict:
    """Which models produced these numbers (bge/cross-encoder/LLM vs fallbacks).

    Loads each module separately, so a member can evaluate their module before the others exist.
    """
    from core import llm

    out = {"classifier": "not built", "dense_encoder": "not built", "reranker": "not built",
           "llm": config.LLM_MODEL if llm.available() else "unavailable (fallbacks active)",
           "mode": "real", "llm_available": llm.available()}
    if config.MODELS_PKL.exists():
        from classification import TicketClassifier

        out["classifier"] = TicketClassifier.load().meta.get("version")
    if config.INDEX_PKL.exists():
        from retrieval import Retriever, load_reranker

        rr = load_reranker()
        out["dense_encoder"] = Retriever.load().encoder.name
        out["reranker"] = getattr(rr, "name", "none") if rr is not None else "none"
    return out
