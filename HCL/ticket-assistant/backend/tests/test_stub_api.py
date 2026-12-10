"""The API in stub mode: no trained models, only core/fixtures. Run alone: python -m pytest backend"""
import pytest

from core import config


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from backend import api

    old = config.BACKEND_STUB
    config.BACKEND_STUB = "1"
    api._state.clear()
    with TestClient(api.app) as c:
        yield c
    api._state.clear()
    config.BACKEND_STUB = old


def test_health_reports_stub_mode(client):
    h = client.get("/health").json()
    assert h["mode"] == "stub" and h["model_versions"]["classifier"].startswith("stub")


def test_analyze_routes_to_scenarios(client):
    a = client.post("/analyze", json={"title": "SAP login broken after password reset",
                                      "description": "AADSTS50173 since this morning"}).json()
    assert a["recommendation"]["overall_confidence"] == "High"
    assert a["similar_tickets"] and a["recommendation"]["steps"]
    p1 = client.post("/analyze", json={"title": "Tax API timing out",
                                       "description": "vendor endpoint connection timeout, outage"}).json()
    assert p1["recommendation"]["human_review_required"]
    low = client.post("/analyze", json={"title": "nothing works", "description": "help, computer not ok"}).json()
    assert low["recommendation"]["overall_confidence"] == "Low"


def test_supporting_routes_work_without_models(client):
    assert client.get("/queue").json()
    t = client.get("/tickets", params={"category": "Access"}).json()
    assert t["results"] and all(r["category"] == "Access" for r in t["results"])
    first = t["results"][0]["id"]
    assert client.get(f"/tickets/{first}").status_code == 200
    assert client.get("/kb/KB-007").json()["steps"]
    assert client.get("/mttr").status_code == 200
