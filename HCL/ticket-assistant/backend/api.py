"""FastAPI routes + CORS. Owner: backend member.

    python run.py api                      # or: uvicorn backend.api:app --port 8000
    open http://localhost:8000/docs        # auto-generated API docs (deliverable)
"""
from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response

from backend import db, mttr
from core import config, llm
from backend.pipeline import Resources, analyze
from core.redact import mask_restricted, redact
from core.schemas import Analysis, FeedbackIn, TicketIn

_state: dict = {}
_lock = threading.Lock()


def res() -> Resources:
    with _lock:
        if "res" not in _state:
            _state["res"] = Resources.auto()
        return _state["res"]


def historical() -> list[dict]:
    return res().retriever.docs


def _queue() -> list[dict]:
    """Test-split tickets play the role of new incoming tickets."""
    if "queue" not in _state:
        path = config.SPLITS / "test.json"
        test = (json.loads(path.read_text(encoding="utf-8")) if path.exists() and res().mode == "real"
                else res().retriever.docs)  # stub mode: the fixture tickets
        preds = res().classifier.predict([redact(f"{t['title']}\n{t['description']}").text for t in test])
        order = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}
        q = [{"ticket_id": t["ticket_id"], "title": t["title"], "description": t["description"],
              "created_at": t["created_at"], "predicted_priority": p["priority"]["label"],
              "priority_confidence": p["priority"]["confidence"], "predicted_category": p["category"]["label"],
              "short_summary": t["short_summary"]} for t, p in zip(test, preds)]
        q.sort(key=lambda x: (order[x["predicted_priority"]], x["created_at"]))  # priority, then oldest first
        _state["queue"] = q
    return _state["queue"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    res()
    db.engine()
    yield


app = FastAPI(
    title="IT Ticket Assistant API",
    version="1.0.0",
    description="Classifies an incoming IT ticket, retrieves similar resolved tickets and recommends a "
                "resolution in which every step cites its source. Analyze and recommend only: a human analyst "
                "reviews every output.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    r = res()
    return {"status": "ok", "mode": r.mode, "tickets_indexed": len(r.retriever.docs),
            "kb_articles": len(r.retriever.kb_docs),
            "llm_available": llm.available(), "model_versions": r.versions(),
            "thresholds": {k: v for k, v in config.load_thresholds().items() if not k.startswith("_")}}


@app.post("/analyze", response_model=Analysis)
def analyze_ticket(t: TicketIn) -> Analysis:
    a, _ = analyze(t, res())
    db.save_analysis(a, {"title": redact(t.title).text, "description": redact(t.description).text,
                         "application": t.application, "affected_service": t.affected_service,
                         "environment": t.environment}, t.role)
    return a


@app.post("/feedback")
def feedback(f: FeedbackIn) -> dict:
    try:
        fid = db.add_feedback(f)
    except KeyError:
        raise HTTPException(404, f"analysis {f.analysis_id} not found")
    return {"ok": True, "feedback_id": fid}


@app.post("/analyses/{analysis_id}/resolve")
def resolve(analysis_id: str) -> dict:
    """Stamp resolved_at so live assisted MTTR can be measured."""
    try:
        row = db.mark_resolved(analysis_id)
    except KeyError:
        raise HTTPException(404, "analysis not found")
    return {"ok": True, "resolved_at": row.resolved_at.isoformat()}


@app.get("/analyses")
def analyses(limit: int = 20) -> list[dict]:
    return db.recent(limit)


@app.get("/tickets")
def tickets(q: Optional[str] = None, application: Optional[str] = None, category: Optional[str] = None,
            status: Optional[str] = None, assignment_group: Optional[str] = None,
            environment: Optional[str] = None, date_from: Optional[datetime] = None,
            date_to: Optional[datetime] = None, role: str = "analyst",
            limit: int = Query(50, le=500)) -> dict:
    """Search historical tickets with filters (FR-07). With q, results are ranked by the hybrid retriever."""
    r = res()
    filters = {k: v for k, v in dict(application=application, category=category, status=status,
                                     assignment_group=assignment_group, environment=environment,
                                     date_from=date_from, date_to=date_to).items() if v}
    if q:
        qi = r.retriever.query_info(q, "")
        hits = r.retriever.search(qi, filters=filters, k=min(limit, 20))
        rows = [{**{k: h[k] for k in ("id", "title", "short_summary", "category", "subcategory", "priority",
                                       "status", "application", "affected_service", "assignment_group",
                                       "created_at", "restricted", "kb_id")},
                 "score": h["score"], "match_reason": h["match_reason"]} for h in hits]
    else:
        mask = r.retriever._mask(filters, None)
        docs = [d for d, m in zip(r.retriever.docs, mask) if m]
        docs.sort(key=lambda d: d["created_at"], reverse=True)
        rows = [{"id": d["ticket_id"], **{k: d[k] for k in ("title", "short_summary", "category", "subcategory",
                                                            "priority", "status", "application",
                                                            "affected_service", "assignment_group",
                                                            "created_at", "restricted", "kb_id")}}
                for d in docs[:limit]]
    rows = [mask_restricted(x, role) for x in rows]
    facets = {k: sorted({d[k] for d in r.retriever.docs})
              for k in ("application", "category", "status", "assignment_group", "environment")}
    return {"count": len(rows), "results": rows, "facets": facets}


@app.get("/tickets/{ticket_id}")
def ticket(ticket_id: str, role: str = "analyst") -> dict:
    r = res()
    i = r.retriever.id_to_idx.get(ticket_id)
    if i is None:
        raise HTTPException(404, "ticket not found")
    d = dict(r.retriever.docs[i])
    d["description"] = redact(d["description"]).text
    return mask_restricted(d, role)


@app.get("/queue")
def queue(limit: int = 50) -> list[dict]:
    return _queue()[:limit]


@app.get("/kb/{kb_id}")
def kb(kb_id: str) -> dict:
    k = res().kb_lookup.get(kb_id)
    if not k:
        raise HTTPException(404, "KB article not found")
    path = config.KB_DIR / f"{kb_id}.md"
    md = path.read_text(encoding="utf-8") if path.exists() else ""
    return {**{x: k[x] for x in ("id", "title", "cause", "steps", "category")}, "markdown": md}


@app.get("/mttr")
def get_mttr() -> dict:
    return mttr.report(historical(), db.all_analyses())


@app.get("/eval/summary")
def eval_summary() -> dict:
    p = config.EVAL_RESULTS / "summary.json"
    if not p.exists():
        raise HTTPException(404, "run `python run.py eval` first")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/audit/export", response_class=PlainTextResponse)
def audit_export() -> Response:
    # BOM so Excel on Windows detects UTF-8; other tools ignore it
    return Response("\ufeff" + db.export_csv(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=audit_export.csv"})
