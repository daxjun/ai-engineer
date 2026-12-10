"""SQLite audit trail and feedback (FR-06, FR-08), timestamps for MTTR (FR-09). Owner: backend member.

Each /analyze call writes one row to `analyses`: redacted input, prediction,
evidence IDs, recommendation, model versions and latency. Analyst verdicts go
to the linked `feedback` table. The raw (unredacted) ticket text is never stored.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, Session, SQLModel, create_engine, select

from core import config


class AnalysisRow(SQLModel, table=True):
    __tablename__ = "analyses"
    id: str = Field(primary_key=True)
    ticket_id: str = Field(index=True)
    role: str = "analyst"
    input_json: str  # redacted title/description + submitted metadata
    redactions: str = "[]"
    category: str = ""
    subcategory: str = ""
    priority: str = ""
    prediction_json: str
    evidence_ids: str
    summary_json: str
    recommendation_json: str
    confidence: str
    generator: str
    model_versions: str
    latency_ms: int
    created_at: datetime
    recommended_at: datetime
    resolved_at: Optional[datetime] = None


class FeedbackRow(SQLModel, table=True):
    __tablename__ = "feedback"
    id: Optional[int] = Field(default=None, primary_key=True)
    analysis_id: str = Field(foreign_key="analyses.id", index=True)
    target_type: str
    target_id: str
    verdict: str
    comment: Optional[str] = None
    analyst: Optional[str] = None
    created_at: datetime


_engine = None


def engine():
    global _engine
    if _engine is None:
        config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        # as_posix(): forward slashes give a valid SQLite URL on Windows (C:/...) and Linux alike
        _engine = create_engine(f"sqlite:///{config.DB_PATH.resolve().as_posix()}",
                                connect_args={"check_same_thread": False})
        SQLModel.metadata.create_all(_engine)
    return _engine


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def save_analysis(analysis, redacted_input: dict, role: str) -> None:
    a = analysis
    row = AnalysisRow(
        id=a.analysis_id, ticket_id=a.ticket_id, role=role,
        input_json=json.dumps(redacted_input), redactions=json.dumps(a.redactions),
        category=a.classification.category.label, subcategory=a.classification.subcategory.label,
        priority=a.classification.priority.label,
        prediction_json=a.classification.model_dump_json(),
        evidence_ids=json.dumps([s.id for s in a.similar_tickets] + [k.id for k in a.kb_articles]),
        summary_json=a.summary.model_dump_json(),
        recommendation_json=a.recommendation.model_dump_json(),
        confidence=a.recommendation.overall_confidence, generator=a.recommendation.generator,
        model_versions=json.dumps(a.model_versions), latency_ms=a.latency_ms,
        created_at=_dt(a.created_at), recommended_at=_dt(a.recommended_at),
    )
    with Session(engine()) as s:
        s.add(row)
        s.commit()


def add_feedback(fb) -> int:
    with Session(engine()) as s:
        if s.get(AnalysisRow, fb.analysis_id) is None:
            raise KeyError(fb.analysis_id)
        row = FeedbackRow(analysis_id=fb.analysis_id, target_type=fb.target_type, target_id=fb.target_id,
                          verdict=fb.verdict, comment=fb.comment, analyst=fb.analyst,
                          created_at=datetime.now(timezone.utc))
        s.add(row)
        s.commit()
        s.refresh(row)
        return row.id


def mark_resolved(analysis_id: str, when: Optional[datetime] = None) -> AnalysisRow:
    with Session(engine()) as s:
        row = s.get(AnalysisRow, analysis_id)
        if row is None:
            raise KeyError(analysis_id)
        row.resolved_at = when or datetime.now(timezone.utc)
        s.add(row)
        s.commit()
        s.refresh(row)
        return row


def recent(limit: int = 20) -> list[dict]:
    with Session(engine()) as s:
        rows = s.exec(select(AnalysisRow).order_by(AnalysisRow.created_at.desc()).limit(limit)).all()
        fb = s.exec(select(FeedbackRow)).all()
    counts: dict = {}
    for f in fb:
        counts.setdefault(f.analysis_id, {}).setdefault(f.verdict, 0)
        counts[f.analysis_id][f.verdict] += 1
    return [{"analysis_id": r.id, "ticket_id": r.ticket_id, "category": r.category, "priority": r.priority,
             "confidence": r.confidence, "generator": r.generator, "latency_ms": r.latency_ms,
             "created_at": r.created_at.isoformat(), "resolved_at": r.resolved_at.isoformat() if r.resolved_at else None,
             "title": json.loads(r.input_json).get("title", ""), "feedback": counts.get(r.id, {})} for r in rows]


def all_analyses() -> list[AnalysisRow]:
    with Session(engine()) as s:
        return list(s.exec(select(AnalysisRow)).all())


def export_csv() -> str:
    """Analyses joined with feedback (one row per feedback item, or one row if none)."""
    with Session(engine()) as s:
        rows = s.exec(select(AnalysisRow).order_by(AnalysisRow.created_at)).all()
        fbs = s.exec(select(FeedbackRow)).all()
    by_a: dict = {}
    for f in fbs:
        by_a.setdefault(f.analysis_id, []).append(f)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["analysis_id", "ticket_id", "role", "created_at", "recommended_at", "resolved_at", "latency_ms",
                "title_redacted", "redactions", "category", "subcategory", "priority", "confidence", "generator",
                "evidence_ids", "model_versions", "feedback_target_type", "feedback_target_id", "feedback_verdict",
                "feedback_comment", "feedback_at"])
    for r in rows:
        title = json.loads(r.input_json).get("title", "")
        base = [r.id, r.ticket_id, r.role, r.created_at.isoformat(), r.recommended_at.isoformat(),
                r.resolved_at.isoformat() if r.resolved_at else "", r.latency_ms, title, r.redactions, r.category,
                r.subcategory, r.priority, r.confidence, r.generator, r.evidence_ids, r.model_versions]
        for f in by_a.get(r.id) or [None]:
            w.writerow(base + ([f.target_type, f.target_id, f.verdict, f.comment or "", f.created_at.isoformat()]
                               if f else ["", "", "", "", ""]))
    return buf.getvalue()
