"""API tests on the real models (skipped until classification and retrieval are built)."""
import pytest

from core import config

_ready = config.artifacts_ready()
pytestmark = pytest.mark.skipif(not all(_ready[m] for m in ("data", "classification", "retrieval")),
                                reason="not built yet: run `python run.py`")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from backend import api

    old = config.BACKEND_STUB
    config.BACKEND_STUB = "0"
    api._state.clear()
    with TestClient(api.app) as c:
        yield c
    api._state.clear()
    config.BACKEND_STUB = old


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["tickets_indexed"] > 800


def test_analyze_end_to_end_and_audit(client):
    body = {"title": "Can't sign in to SAP after password change",
            "description": "Since my password reset SAP shows AADSTS50173. Call me on +91 98765 43210."}
    a = client.post("/analyze", json=body).json()
    assert a["redactions"] == ["phone"]
    assert a["classification"]["category"]["label"] == "Access"
    assert a["similar_tickets"] and a["recommendation"]["overall_confidence"] in ("High", "Medium", "Low")
    retrieved = {s["id"] for s in a["similar_tickets"]} | {k["id"] for k in a["kb_articles"]}
    for p in a["recommendation"]["paths"]:
        for s in p["steps"]:
            assert s["source_id"].startswith(("INC-", "KB-"))
    assert a["recommended_at"] >= a["created_at"]

    fb = client.post("/feedback", json={"analysis_id": a["analysis_id"], "target_type": "match",
                                        "target_id": a["similar_tickets"][0]["id"], "verdict": "useful"})
    assert fb.status_code == 200
    assert client.post("/feedback", json={"analysis_id": "nope", "target_type": "match", "target_id": "x",
                                          "verdict": "useful"}).status_code == 404
    assert client.post(f"/analyses/{a['analysis_id']}/resolve").status_code == 200
    csv_text = client.get("/audit/export").text
    assert a["analysis_id"] in csv_text and "useful" in csv_text
    assert "98765" not in csv_text  # raw PII never stored
    _ = retrieved


def test_vague_ticket_escalates(client):
    a = client.post("/analyze", json={"title": "help", "description": "nothing works today, please call me"}).json()
    assert a["recommendation"]["overall_confidence"] == "Low"
    assert a["recommendation"]["fallback"]["action"] == "escalate"


def test_search_filters_queue_mttr(client):
    r = client.get("/tickets", params={"category": "Network", "limit": 10}).json()
    assert r["results"] and all(t["category"] == "Network" for t in r["results"])
    r2 = client.get("/tickets", params={"q": "AADSTS50173"}).json()
    assert r2["results"][0]["category"] == "Access"
    q = client.get("/queue").json()
    order = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}
    assert [order[x["predicted_priority"]] for x in q] == sorted(order[x["predicted_priority"]] for x in q)
    m = client.get("/mttr").json()
    assert m["baseline"]["_all"]["n"] > 0
