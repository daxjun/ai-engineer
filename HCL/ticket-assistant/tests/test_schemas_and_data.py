import json

import pytest
from pydantic import ValidationError

from core import config
from core.schemas import PRIORITY_MATRIX, TAXONOMY, Ticket

BASE = {
    "ticket_id": "INC-0412", "title": "Can't sign in to SAP after password change",
    "description": "Hi team, since I changed my password SAP keeps showing AADSTS50173.",
    "short_summary": "SAP SSO login fails with AADSTS50173 after a password reset.",
    "long_summary": "User cannot sign in to SAP. The error is AADSTS50173. One user is affected.",
    "category": "Access", "subcategory": "SSO", "impact": "Low", "urgency": "High", "priority": "P3",
    "sla_hours": 24, "affected_service": "Azure AD", "application": "SAP", "environment": "Prod",
    "assignment_group": "Identity L2", "status": "Resolved", "resolution_notes": "Revoked refresh tokens.",
    "kb_id": "KB-007", "duplicate_group_id": "T07", "restricted": False,
    "created_at": "2026-07-14T09:12:00", "resolved_at": "2026-07-14T15:40:00", "is_synthetic": True,
}


def test_valid_ticket():
    Ticket.model_validate(BASE)


@pytest.mark.parametrize("patch", [
    {"priority": "P1"},                                   # breaks impact x urgency
    {"subcategory": "VPN"},                               # not under Access
    {"short_summary": " ".join(["word"] * 21)},           # > 20 words
    {"resolved_at": "2026-07-14T08:00:00"},               # before created_at
    {"sla_hours": 8},                                     # wrong SLA for P3
])
def test_invalid_tickets_rejected(patch):
    with pytest.raises(ValidationError):
        Ticket.model_validate({**BASE, **patch})


def test_priority_matrix_matches_design():
    assert PRIORITY_MATRIX[("High", "High")] == "P1"
    assert PRIORITY_MATRIX[("Low", "Low")] == "P4"
    assert PRIORITY_MATRIX[("Medium", "Medium")] == "P3"


@pytest.mark.skipif(not config.TICKETS_JSON.exists(), reason="run python run.py data json split first")
def test_generated_dataset_matches_design():
    tickets = json.loads(config.TICKETS_JSON.read_text(encoding="utf-8"))
    assert len(tickets) == 1000
    pr = {p: sum(t["priority"] == p for t in tickets) for p in ("P1", "P2", "P3", "P4")}
    assert pr == {"P1": 100, "P2": 200, "P3": 450, "P4": 250}
    assert all(t["is_synthetic"] for t in tickets)
    assert {t["category"] for t in tickets} == set(TAXONOMY)
    test = json.loads((config.SPLITS / "test.json").read_text(encoding="utf-8"))
    assert sum(t["priority"] == "P1" for t in test) == 15
    train_ids = {t["ticket_id"] for t in json.loads((config.SPLITS / "train.json").read_text(encoding="utf-8"))}
    assert not train_ids & {t["ticket_id"] for t in test}
