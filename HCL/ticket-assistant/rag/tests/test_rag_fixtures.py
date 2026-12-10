"""RAG on the recorded scenarios: no classifier, retriever or backend needed.

Run alone: python -m pytest rag
"""
from core import config
from core.interfaces import check_gate, check_recommendation
from core.samples import scenarios
from rag import confidence, recommender, summarizer

TH = dict(config.DEFAULT_THRESHOLDS)  # design defaults, so results do not depend on tuning


def _run(name):
    sc = scenarios()[name]
    t = sc["ticket"]
    rec = recommender.recommend(t["title"], t["description"], sc["similar"], sc["kb"], role="analyst")
    sig = confidence.signals(sc["classification"], sc["similar"], rec["llm_category"], TH)
    gate = confidence.gate(sig, TH, f"{t['title']}\n{t['description']}")
    retrieved = {s["id"] for s in sc["similar"]} | {k["id"] for k in sc["kb"]}
    return rec, gate, retrieved


def test_duplicate_scenario_is_high_and_cited():
    rec, gate, retrieved = _run("sso_duplicate")
    assert check_recommendation(rec, retrieved) == [] and check_gate(gate) == []
    assert gate["level"] == "High"
    assert rec["paths"][0].steps[0].source_id.startswith("INC-")


def test_p1_scenario_requires_human_review():
    _, gate, _ = _run("p1_outage")
    assert gate["human_review_required"] and gate["banner"].startswith("P1")


def test_vague_scenario_escalates():
    rec, gate, retrieved = _run("vague")
    assert check_recommendation(rec, retrieved) == []
    assert gate["level"] == "Low" and gate["fallback"]["action"] == "escalate"
    assert "error code" in gate["fallback"]["ask_for"]


def test_summaries_on_every_scenario():
    for sc in scenarios().values():
        s = summarizer.summarize(sc["ticket"]["title"], sc["ticket"]["description"])
        assert s.short and len(s.short.split()) <= 20 and s.long
