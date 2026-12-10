"""Smoke tests: python -m pytest -q"""
import os
import tempfile

os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.redact import redact  # noqa: E402

client = TestClient(app)


def analyze(title, desc, service="", role="L1_analyst"):
    r = client.post("/api/analyze", json={"title": title, "description": desc, "service": service},
                    headers={"X-Role": role})
    assert r.status_code == 200
    return r.json()


def test_redaction():
    out = redact("mail a.b@example.com call +91 9876543210 ip 10.1.2.3 EMP123456 password is Secret1")
    assert "example.com" not in out and "9876543210" not in out and "10.1.2.3" not in out
    assert "EMP123456" not in out and "Secret1" not in out


def test_end_to_end_high_confidence():
    r = analyze("VPN gateway full", "Many remote users cannot connect to VPN, error maximum sessions reached",
                "GlobalProtect VPN")
    assert r["classification"]["category"] == "Network"
    assert r["confidence"]["level"] in ("HIGH", "MEDIUM")
    p = r["recommendation"]["paths"][0]
    assert p["evidence"] and all(e["source_id"] and e["reason"] for e in p["evidence"])


def test_keyword_trap_outlook_password():
    r = analyze("Outlook password prompt", "Outlook keeps prompting for my password even though it is correct", "Outlook")
    assert r["classification"]["subcategory"] == "Outlook Sync / Prompts"


def test_vague_ticket_escalates():
    r = analyze("Help", "It doesn't work.")
    assert r["confidence"]["level"] == "LOW"
    assert r["confidence"]["action"] in ("CLARIFY", "ESCALATE")


def test_rbac_hides_confidential():
    q = ("Payroll Portal down", "Payroll Portal returns 503 service unavailable after the release", "Payroll Portal")
    l1 = analyze(*q, role="L1_analyst")
    l2 = analyze(*q, role="L2_analyst")
    assert not any(m["confidential"] for m in l1["similar_tickets"])
    assert l1["hidden_restricted_matches"] > 0
    assert any(m["confidential"] for m in l2["similar_tickets"])


def test_feedback_resolve_audit_metrics():
    r = analyze("Printer not printing", "print jobs stuck in the queue", "Print Server")
    aid = r["analysis_id"]
    tid = r["similar_tickets"][0]["ticket_id"]
    assert client.post("/api/feedback", json={"analysis_id": aid, "target_type": "match", "target_id": tid,
                                              "verdict": "useful"}).status_code == 200
    assert client.post("/api/resolve", json={"analysis_id": aid, "decision": "accepted", "path_used": "P1"}).status_code == 200
    audit = client.get("/api/audit").json()
    a = next(x for x in audit if x["id"] == aid)
    assert a["reviewer_decision"] == "accepted" and a["feedback"] and a["resolved_at"]
    m = client.get("/api/metrics").json()
    assert m["baseline_mttr"]["overall_hours"] > 0 and m["live"]["live_resolved_count"] >= 1
    assert client.get("/api/audit/export?format=csv").status_code == 200


def test_search_filters():
    r = client.get("/api/search", params={"q": "vpn", "category": "Network", "status": "Closed"}).json()
    assert r["results"] and all(x["category"] == "Network" and x["status"] == "Closed" for x in r["results"])
