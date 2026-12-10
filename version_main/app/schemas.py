"""The JSON contract. Owner: E (written together at 0:20, then frozen).

One set of Pydantic models enforces the contract for the dataset JSON, the API
and the LLM output. Changing a field here is a team decision, not a local edit.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    """Sentence splitter that does not break on IPs, versions or error codes."""
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]

# ------------------------------------------------------------------ taxonomy
TAXONOMY: dict[str, list[str]] = {
    "Access": ["SSO", "Password reset", "MFA", "Permissions"],
    "Application": ["Crash", "Performance", "Error message", "Licence"],
    "Network": ["VPN", "Wi-Fi", "DNS", "Firewall"],
    "Email & Collaboration": ["Outlook", "Teams", "Calendar", "Shared mailbox"],
    "Hardware": ["Laptop", "Printer", "Peripherals"],
    "Infrastructure & Config": ["Server", "Database", "Deployment config", "Certificates"],
    "General / Service request": [
        "How-to",
        "Software install",
        "New equipment",
        "Account request",
        "Needs triage",
    ],
}
CATEGORIES = list(TAXONOMY)
SUBCATEGORIES = [s for subs in TAXONOMY.values() for s in subs]
SUBCAT_TO_CAT = {s: c for c, subs in TAXONOMY.items() for s in subs}

Level = Literal["High", "Medium", "Low"]
Priority = Literal["P1", "P2", "P3", "P4"]
Environment = Literal["Prod", "UAT", "Dev"]
Status = Literal["Resolved", "Closed", "In Progress"]
Verdict = Literal["useful", "incorrect", "unresolved"]
Role = Literal["analyst", "privileged"]

PRIORITY_MATRIX = {
    ("High", "High"): "P1", ("High", "Medium"): "P2", ("High", "Low"): "P3",
    ("Medium", "High"): "P2", ("Medium", "Medium"): "P3", ("Medium", "Low"): "P4",
    ("Low", "High"): "P3", ("Low", "Medium"): "P4", ("Low", "Low"): "P4",
}
SLA_HOURS = {"P1": 4, "P2": 8, "P3": 24, "P4": 72}


# ------------------------------------------------------------------ dataset
class Ticket(BaseModel):
    """One historical ticket in data/tickets.json."""

    ticket_id: str = Field(pattern=r"^INC-\d{4,}$")
    title: str = Field(min_length=3)
    description: str = Field(min_length=10)
    short_summary: str
    long_summary: str
    category: str
    subcategory: str
    impact: Level
    urgency: Level
    priority: Priority
    sla_hours: int
    affected_service: str
    application: str
    environment: Environment
    assignment_group: str
    status: Status
    resolution_notes: str = ""
    kb_id: Optional[str] = None
    duplicate_group_id: Optional[str] = None
    restricted: bool = False
    created_at: datetime
    resolved_at: Optional[datetime] = None
    is_synthetic: bool = True

    @field_validator("short_summary")
    @classmethod
    def _short_is_short(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("short_summary is empty")
        if len(v.split()) > 20:
            raise ValueError("short_summary longer than 20 words")
        return v

    @field_validator("long_summary")
    @classmethod
    def _long_has_sentences(cls, v: str) -> str:
        n = len(split_sentences(v))
        # Spec is 3-5 sentences; allow 2-6 so one merged or split sentence from
        # the LLM does not reject an otherwise good record.
        if not 2 <= n <= 6:
            raise ValueError(f"long_summary should be 3-5 sentences, got {n}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> "Ticket":
        if self.category not in TAXONOMY:
            raise ValueError(f"unknown category {self.category!r}")
        if self.subcategory not in TAXONOMY[self.category]:
            raise ValueError(f"{self.subcategory!r} is not a subcategory of {self.category!r}")
        if PRIORITY_MATRIX[(self.impact, self.urgency)] != self.priority:
            raise ValueError("priority does not match the impact x urgency matrix")
        if self.sla_hours != SLA_HOURS[self.priority]:
            raise ValueError("sla_hours does not match priority")
        if self.status in ("Resolved", "Closed"):
            if self.resolved_at is None or not self.resolution_notes.strip():
                raise ValueError("resolved ticket needs resolved_at and resolution_notes")
            if self.resolved_at <= self.created_at:
                raise ValueError("resolved_at must be after created_at")
        return self


# ------------------------------------------------------------------ API in
class SearchFilters(BaseModel):
    application: Optional[str] = None
    category: Optional[str] = None
    status: Optional[str] = None
    assignment_group: Optional[str] = None
    environment: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None


class TicketIn(BaseModel):
    """What the analyst submits to POST /analyze."""

    title: str = Field(min_length=3)
    description: str = Field(min_length=3)
    ticket_id: Optional[str] = None
    application: Optional[str] = None
    affected_service: Optional[str] = None
    environment: Optional[str] = None
    created_at: Optional[datetime] = None
    role: Role = "analyst"
    filters: Optional[SearchFilters] = None


class FeedbackIn(BaseModel):
    analysis_id: str
    target_type: Literal["match", "recommendation", "step"]
    target_id: str
    verdict: Verdict
    comment: Optional[str] = None
    analyst: Optional[str] = None


# ------------------------------------------------------------------ API out
class FieldPrediction(BaseModel):
    label: str
    confidence: float
    alternatives: list[tuple[str, float]] = []


class Classification(BaseModel):
    category: FieldPrediction
    subcategory: FieldPrediction
    priority: FieldPrediction
    top_terms: list[str] = []
    second_opinion: Optional[dict] = None  # LLM (or retrieval-consensus) category check


class Summary(BaseModel):
    short: str
    long: str
    generator: Literal["llm", "extractive"] = "extractive"


class SimilarTicket(BaseModel):
    id: str
    score: float
    is_duplicate: bool
    match_reason: str
    status: str
    excerpt: str
    title: str = ""
    short_summary: str = ""
    category: str = ""
    subcategory: str = ""
    priority: str = ""
    affected_service: str = ""
    application: str = ""
    kb_id: Optional[str] = None
    resolution_notes: str = ""
    restricted: bool = False
    created_at: Optional[str] = None
    ranks: dict = {}  # per-method ranks, for explainability and evaluation


class KBArticleRef(BaseModel):
    id: str
    title: str
    score: float
    excerpt: str
    steps: list[str] = []


class RecommendationStep(BaseModel):
    text: str
    source_id: str
    excerpt: str
    why: str


class ResolutionPath(BaseModel):
    title: str
    steps: list[RecommendationStep]
    support: list[str] = []  # ticket / KB ids that back this path


class Fallback(BaseModel):
    action: Literal["escalate"] = "escalate"
    to: str
    ask_for: list[str] = []
    message: str = ""


class Recommendation(BaseModel):
    steps: list[RecommendationStep]
    paths: list[ResolutionPath] = []
    overall_confidence: Level
    fallback: Optional[Fallback] = None
    generator: Literal["llm", "extractive"]
    human_review_required: bool = False
    banner: Optional[str] = None
    dropped_steps: int = 0
    reasons: list[str] = []


class Analysis(BaseModel):
    analysis_id: str
    ticket_id: str
    redactions: list[str]
    summary: Summary
    classification: Classification
    similar_tickets: list[SimilarTicket]
    kb_articles: list[KBArticleRef] = []
    recommendation: Recommendation
    signals: dict = {}
    model_versions: dict = {}
    created_at: str
    recommended_at: str
    latency_ms: int


# ------------------------------------------------------------------ LLM output
class LLMStep(BaseModel):
    text: str
    source_id: str
    excerpt: str
    why: str


class LLMPath(BaseModel):
    title: str
    steps: list[LLMStep]


class LLMRecommendation(BaseModel):
    paths: list[LLMPath] = Field(min_length=1, max_length=3)


class LLMSummary(BaseModel):
    short_summary: str
    long_summary: str


class LLMSummaryBatch(BaseModel):
    items: list[dict]


class LLMClassification(BaseModel):
    category: str
    subcategory: str
