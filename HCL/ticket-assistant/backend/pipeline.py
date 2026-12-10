"""The /analyze pipeline, shared by the API and the evaluation scripts. Owner: backend member.

redaction -> classifier -> retriever (+ KB) -> summarizer -> recommender
-> confidence gate. Only the summarizer and recommender call the LLM, and
the recommender's output is post-checked before the gate sees it.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from core import config, llm
from core.interfaces import Classifier, Retriever
from core.redact import mask_restricted, redact
from rag import confidence, recommender, summarizer
from core.schemas import (Analysis, Classification, FieldPrediction, KBArticleRef, Recommendation,
                         SimilarTicket, Summary, TicketIn)


@dataclass
class Resources:
    """The models the pipeline runs on. Anything matching core.interfaces works."""

    classifier: Classifier
    retriever: Retriever
    kb_lookup: dict = field(default_factory=dict)
    mode: str = "real"

    @classmethod
    def load(cls) -> "Resources":
        """Real models: needs `python run.py train retrieval-build` to have run."""
        from classification import TicketClassifier
        from retrieval import Retriever as RealRetriever, load_reranker

        clf = TicketClassifier.load()
        r = RealRetriever.load()
        r.reranker = load_reranker()
        return cls(clf, r, {k["id"]: k for k in r.kb_docs}, mode="real")

    @classmethod
    def stub(cls) -> "Resources":
        """Recorded fixtures instead of classification and retrieval (see backend/stubs.py)."""
        from backend.stubs import Scenarios, StubClassifier, StubRetriever

        sc = Scenarios()
        r = StubRetriever(sc)
        return cls(StubClassifier(sc), r, {k["id"]: k for k in r.kb_docs}, mode="stub")

    @classmethod
    def auto(cls) -> "Resources":
        """BACKEND_STUB=auto (default): real models when built, fixtures otherwise."""
        ready = config.artifacts_ready()
        if config.BACKEND_STUB == "1":
            return cls.stub()
        if config.BACKEND_STUB == "0" or (ready["classification"] and ready["retrieval"]):
            return cls.load()
        print("backend: classification/retrieval artifacts not built -> stub mode (core/fixtures). "
              "Run `python run.py train retrieval-build` for the real models.", flush=True)
        return cls.stub()

    def versions(self) -> dict:
        rr = self.retriever.reranker
        return {
            "classifier": self.classifier.meta.get("version"),
            "dense_encoder": self.retriever.encoder.name,
            "reranker": getattr(rr, "name", "none") if rr is not None else "none",
            "llm": (config.LLM_MODEL if llm.available() else "unavailable (fallbacks active)"),
            "mode": self.mode,
        }


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def analyze(tin: TicketIn, res: Resources, th: Optional[dict] = None) -> tuple[Analysis, dict]:
    """Returns the public Analysis plus internals (raw candidates) for audit and evaluation."""
    th = th or config.load_thresholds()
    t0 = time.perf_counter()
    created = tin.created_at or _now()

    # 1. redaction, before anything is indexed, compared or sent to an LLM
    r_title, r_desc = redact(tin.title), redact(tin.description)
    redactions = list(dict.fromkeys(r_title.types + r_desc.types))
    title, desc = r_title.text, r_desc.text

    # 2. classifier (calibrated probabilities)
    cls = res.classifier.predict([f"{title}\n{desc}"])[0]

    # 3. retriever: metadata filter -> BM25 + dense -> RRF -> service boost -> rerank top 20
    q = res.retriever.query_info(title, desc, application=tin.application, service=tin.affected_service,
                                 environment=tin.environment, category=cls["category"]["label"])
    filters = tin.filters.model_dump(exclude_none=True) if tin.filters else None
    similar = res.retriever.search(q, filters=filters, k=config.RERANK_TOP, th=th)
    kbs = res.retriever.search_kb(q, similar, th=th)

    # 4. summaries (LLM, extractive fallback) and cited recommendation (LLM, extractive fallback)
    summary = summarizer.summarize(title, desc, already_redacted=True)
    rec = recommender.recommend(title, desc, similar, kbs, tin.role, res.kb_lookup)

    # 5. confidence gate over calibrated signals, never the LLM's own certainty
    sig = confidence.signals(cls, similar, rec["llm_category"], th)
    g = confidence.gate(sig, th, f"{title}\n{desc}")

    paths = rec["paths"]
    recommendation = Recommendation(
        steps=paths[0].steps if paths else [], paths=paths, overall_confidence=g["level"],
        fallback=g["fallback"], generator=rec["generator"], human_review_required=g["human_review_required"],
        banner=g["banner"], dropped_steps=rec["dropped"], reasons=g["reasons"],
    )
    shown = []
    for s in similar[: config.RETURN_TOP]:
        m = mask_restricted(s, tin.role)
        if m.get("restricted") and tin.role != "privileged":
            m["excerpt"] = f"{s['title']} [restricted - title only]"
        shown.append(SimilarTicket(**{k: v for k, v in m.items() if k in SimilarTicket.model_fields}))
    recommended = _now()
    analysis = Analysis(
        analysis_id=str(uuid.uuid4()),
        ticket_id=tin.ticket_id or f"NEW-{uuid.uuid4().hex[:6].upper()}",
        redactions=redactions,
        summary=Summary(short=summary.short, long=summary.long, generator=summary.generator),
        classification=Classification(
            category=FieldPrediction(**cls["category"]), subcategory=FieldPrediction(**cls["subcategory"]),
            priority=FieldPrediction(**cls["priority"]), top_terms=cls["top_terms"],
            second_opinion={"category": sig["second_opinion"], "source": sig["second_opinion_source"]}
            if sig["second_opinion"] else None,
        ),
        similar_tickets=shown,
        kb_articles=[KBArticleRef(**k) for k in kbs],
        recommendation=recommendation,
        signals=sig,
        model_versions={**res.versions(), "summary": summary.generator, "recommendation": rec["generator"]},
        created_at=created.isoformat(),
        recommended_at=recommended.isoformat(),
        latency_ms=int((time.perf_counter() - t0) * 1000),
    )
    internals = {"similar_raw": similar, "query_service": q.service, "query_errors": sorted(q.errors),
                 "sources": rec["sources"], "redaction_counts": {**r_title.counts, **r_desc.counts}}
    return analysis, internals


def analyze_dict(ticket: dict, res: Resources, th: Optional[dict] = None, role: str = "analyst") -> dict:
    tin = TicketIn(**{**ticket, "role": ticket.get("role", role)})
    a, internals = analyze(tin, res, th)
    d = a.model_dump(mode="json")
    d["similar_tickets_raw"] = internals["similar_raw"][: config.RETURN_TOP]
    d["_internals"] = internals
    return d
