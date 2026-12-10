"""FastAPI service + analyst UI.

Run:  uvicorn app.main:app --reload --port 8000   then open http://localhost:8000
"""
import csv
import io
import json
from typing import Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import config as C
from .engine import Engine
from .store import Store

app = FastAPI(title="Intelligent IT Ticket Analysis & Resolution Assistant", version="1.0")
store = Store()
engine = Engine(store=store)
STATIC = C.ROOT / "app" / "static"


def _role(x_role: Optional[str]) -> str:
    return x_role if x_role in C.ROLES else "L1_analyst"


class TicketIn(BaseModel):
    title: str = Field(..., examples=["VPN keeps disconnecting"])
    description: str = Field("", examples=["GlobalProtect connects then drops every few minutes, only me affected"])
    service: str = ""
    environment: str = "Production"
    ticket_ref: Optional[str] = Field(None, description="ID of the ticket in the ITSM tool, if any")
    created_at: Optional[str] = Field(None, description="ISO timestamp the ticket was opened (for MTTR)")
    filters: dict = Field(default_factory=dict, description="application, category, status, assignment_group, "
                                                             "environment, date_from, date_to")


class FeedbackIn(BaseModel):
    analysis_id: int
    target_type: Literal["match", "evidence", "recommendation", "classification"]
    target_id: str
    verdict: Literal["useful", "incorrect", "unresolved"]
    comment: str = ""
    reviewer: str = ""


class ResolveIn(BaseModel):
    analysis_id: int
    decision: Literal["accepted", "modified", "rejected", "escalated"]
    path_used: str = ""
    notes: str = ""
    reviewer: str = ""
    resolved_at: Optional[str] = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "historical_tickets": len(engine.tickets), "kb_articles": len(engine.kb),
            "llm_enabled": C.LLM_ENABLED}


@app.get("/api/meta")
def meta():
    t = engine.tickets
    uniq = lambda f: sorted({r[f] for r in t if r.get(f)})
    return {"taxonomy": engine.taxonomy, "roles": C.ROLES,
            "filters": {"application": uniq("service"), "category": uniq("category"), "status": uniq("status"),
                        "assignment_group": uniq("assignment_group"), "environment": uniq("environment"),
                        "priority": uniq("priority")}}


@app.post("/api/analyze")
def analyze(t: TicketIn, x_role: Optional[str] = Header(None)):
    if not (t.title.strip() or t.description.strip()):
        raise HTTPException(400, "title or description required")
    payload = t.model_dump(exclude={"filters"})
    payload = {k: v for k, v in payload.items() if v is not None}
    return engine.analyze(payload, role=_role(x_role), filters=t.filters)


@app.post("/api/feedback")
def feedback(f: FeedbackIn):
    if not store.get(f.analysis_id):
        raise HTTPException(404, "analysis not found")
    store.add_feedback(f.analysis_id, f.target_type, f.target_id, f.verdict, f.comment, f.reviewer)
    return {"ok": True}


@app.post("/api/resolve")
def resolve(r: ResolveIn):
    if not store.get(r.analysis_id):
        raise HTTPException(404, "analysis not found")
    store.resolve(r.analysis_id, r.decision, r.path_used, r.notes, r.reviewer, r.resolved_at)
    return {"ok": True}


@app.get("/api/search")
def search(q: str = "", application: str = "", category: str = "", status: str = "", assignment_group: str = "",
           environment: str = "", priority: str = "", date_from: str = "", date_to: str = "", k: int = 25,
           x_role: Optional[str] = Header(None)):
    filters = {k_: v for k_, v in dict(application=application, category=category, status=status,
                                       assignment_group=assignment_group, environment=environment, priority=priority,
                                       date_from=date_from, date_to=date_to).items() if v}
    results, hidden = engine.search(q, role=_role(x_role), filters=filters, k=k)
    return {"results": results, "hidden_restricted": hidden}


@app.get("/api/tickets/{ticket_id}")
def ticket(ticket_id: str, x_role: Optional[str] = Header(None)):
    i = engine.retriever.by_id.get(ticket_id)
    if i is None:
        raise HTTPException(404)
    t = engine.tickets[i]
    if t.get("confidential") == "yes" and _role(x_role) not in C.PRIVILEGED_ROLES:
        raise HTTPException(403, "restricted ticket")
    return t


@app.get("/api/audit")
def audit(limit: int = 50):
    return store.list_analyses(limit)


@app.get("/api/audit/export")
def audit_export(format: str = Query("json", pattern="^(json|csv)$")):
    rows = store.list_analyses(100000)
    flat = [{
        "analysis_id": a["id"], "ticket_ref": a["ticket_ref"], "role": a["role"],
        "ticket_created_at": a["ticket_created_at"], "recommendation_at": a["recommendation_at"],
        "resolved_at": a["resolved_at"], "input_title": a["input"]["title"],
        "input_description": a["input"]["description"],  # already redacted at analysis time
        "pred_category": a["classification"]["category"], "pred_subcategory": a["classification"]["subcategory"],
        "pred_priority": a["classification"]["priority"],
        "class_confidence": a["classification"]["subcategory_confidence"],
        "confidence_level": a["confidence"]["level"], "action": a["confidence"]["action"],
        "evidence_ids": " ".join(m["ticket_id"] for m in a["evidence"][:5]),
        "recommended_path": (a["recommendation"]["paths"][0]["summary"] if a["recommendation"]["paths"] else ""),
        "reviewer_decision": a["reviewer_decision"], "path_used": a["path_used"],
        "feedback": json.dumps([{k: f[k] for k in ("target_type", "target_id", "verdict")} for f in a["feedback"]]),
    } for a in rows]
    if format == "json":
        return JSONResponse(flat)
    buf = io.StringIO()
    if flat:
        w = csv.DictWriter(buf, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=audit_export.csv"})


@app.get("/api/metrics")
def metrics():
    ev = C.REPORTS_DIR / "eval_results.json"
    return {"baseline_mttr": engine.baseline_mttr(), "live": store.stats(),
            "evaluation": json.loads(ev.read_text()) if ev.exists() else None}
