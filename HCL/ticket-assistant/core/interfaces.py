"""Module contracts: what each member's code must accept and return.

This file is how the modules talk to each other. Each member may rewrite the
inside of their module freely, as long as the public functions keep these
shapes. Changing a shape here is a team decision (and an update to
core/fixtures/, which `python run.py fixtures` regenerates).

    classification ──ClassificationResult──┐
                                           ├──> backend.pipeline ──Analysis (core/schemas.py)──> API ──> frontend
    retrieval ──SimilarTicketResult, KBResult──┤
                                           │
    rag (summarizer, recommender, gate) <──┘ consumes both, returns RecommendationResult / GateResult

`python run.py check` (and tests/test_contracts.py) validates every module's real
output against these shapes before the integrated app starts.
"""
from __future__ import annotations

from typing import Any, Optional, Protocol, TypedDict, runtime_checkable


# ------------------------------------------------------------------ classification -> pipeline, rag
class FieldPredictionDict(TypedDict):
    label: str
    confidence: float  # calibrated probability, 0..1
    alternatives: list  # [(label, probability), ...] top 3


class ClassificationResult(TypedDict):
    category: FieldPredictionDict
    subcategory: FieldPredictionDict  # always a child of category (see core.schemas.TAXONOMY)
    priority: FieldPredictionDict
    top_terms: list[str]


@runtime_checkable
class Classifier(Protocol):
    meta: dict

    def predict(self, texts: list[str]) -> list[ClassificationResult]: ...


# ------------------------------------------------------------------ retrieval -> pipeline, rag
class SimilarTicketResult(TypedDict):
    id: str
    score: float  # rerank score, 0..1; drives the duplicate flag and the confidence gate
    is_duplicate: bool
    match_reason: str
    status: str
    excerpt: str
    title: str
    short_summary: str
    category: str
    subcategory: str
    priority: str
    affected_service: str
    application: str
    kb_id: Optional[str]
    resolution_notes: str
    restricted: bool
    created_at: str
    assignment_group: str
    duplicate_group_id: Optional[str]  # ground truth, used only by evaluation
    ranks: dict


class KBResult(TypedDict):
    id: str
    title: str
    score: float
    excerpt: str
    steps: list[str]


@runtime_checkable
class Retriever(Protocol):
    docs: list[dict]
    kb_docs: list[dict]

    def query_info(self, title: str, description: str, application: Optional[str] = None,
                   service: Optional[str] = None, environment: Optional[str] = None,
                   category: Optional[str] = None) -> Any: ...

    def search(self, q: Any, filters: Optional[dict] = None, k: int = 5, **kw) -> list[SimilarTicketResult]: ...

    def search_kb(self, q: Any, similar: list[SimilarTicketResult], k: int = 2, **kw) -> list[KBResult]: ...


# ------------------------------------------------------------------ rag -> pipeline
class RecommendationResult(TypedDict):
    paths: list  # list[core.schemas.ResolutionPath], 0-3 paths, every step cites a source id
    generator: str  # "llm" | "extractive"
    dropped: int  # steps removed by the citation check
    llm_category: Optional[str]  # the LLM's own category, used as a second opinion
    sources: list[str]  # ids the recommender was allowed to cite


class GateResult(TypedDict):
    level: str  # "High" | "Medium" | "Low"
    reasons: list[str]
    fallback: Optional[dict]  # {"action": "escalate", "to": ..., "ask_for": [...]} when Low
    banner: Optional[str]
    human_review_required: bool


# ------------------------------------------------------------------ validation helpers
def _missing(obj: Any, td: type) -> list[str]:
    if not isinstance(obj, dict):
        return [f"expected dict, got {type(obj).__name__}"]
    return sorted(k for k in td.__annotations__ if k not in obj)


def check_classification(results: list) -> list[str]:
    errs = []
    for i, r in enumerate(results):
        errs += [f"[{i}] missing {k}" for k in _missing(r, ClassificationResult)]
        for f in ("category", "subcategory", "priority"):
            if isinstance(r, dict) and f in r:
                errs += [f"[{i}].{f} missing {k}" for k in _missing(r[f], FieldPredictionDict)]
                c = r[f].get("confidence") if isinstance(r[f], dict) else None
                if not isinstance(c, (int, float)) or not 0 <= c <= 1:
                    errs.append(f"[{i}].{f}.confidence not a probability: {c!r}")
        if isinstance(r, dict) and "category" in r and "subcategory" in r:
            from core.schemas import SUBCAT_TO_CAT

            if SUBCAT_TO_CAT.get(r["subcategory"]["label"]) != r["category"]["label"]:
                errs.append(f"[{i}] subcategory {r['subcategory']['label']!r} is not under {r['category']['label']!r}")
    return errs


def check_similar(results: list) -> list[str]:
    errs = []
    for i, r in enumerate(results):
        errs += [f"[{i}] missing {k}" for k in _missing(r, SimilarTicketResult)]
        if isinstance(r, dict) and not 0 <= float(r.get("score", -1)) <= 1:
            errs.append(f"[{i}] score outside 0..1: {r.get('score')!r}")
    scores = [r.get("score", 0) for r in results if isinstance(r, dict)]
    if scores != sorted(scores, reverse=True):
        errs.append("results are not sorted by score, best first")
    return errs


def check_kb(results: list) -> list[str]:
    return [f"[{i}] missing {k}" for i, r in enumerate(results) for k in _missing(r, KBResult)]


def check_recommendation(result: dict, retrieved_ids: set) -> list[str]:
    errs = [f"missing {k}" for k in _missing(result, RecommendationResult)]
    for p in result.get("paths", []):
        for s in getattr(p, "steps", []):
            if s.source_id not in retrieved_ids:
                errs.append(f"step cites {s.source_id}, which was not retrieved")
    return errs


def check_gate(result: dict) -> list[str]:
    errs = [f"missing {k}" for k in _missing(result, GateResult)]
    if result.get("level") not in ("High", "Medium", "Low"):
        errs.append(f"level must be High/Medium/Low, got {result.get('level')!r}")
    if result.get("level") == "Low" and not result.get("fallback"):
        errs.append("Low confidence must carry an escalation fallback")
    return errs
