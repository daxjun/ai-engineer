from core import config
from rag import confidence

TH = dict(config.DEFAULT_THRESHOLDS)


def sig(cat_prob=0.9, top1=0.9, agree=3, disagree=False, priority="P3", sub="SSO"):
    return {"cat_prob": cat_prob, "top1": top1, "agree": agree, "disagree": disagree, "second_opinion": "Network" if disagree else None,
            "second_opinion_source": "retrieval" if disagree else None, "priority": priority, "category": "Access",
            "subcategory": sub}


def test_high_medium_low():
    assert confidence.level_for(sig(), TH)[0] == "High"
    assert confidence.level_for(sig(agree=1), TH)[0] == "Medium"
    assert confidence.level_for(sig(cat_prob=0.40), TH)[0] == "Low"
    assert confidence.level_for(sig(top1=0.2), TH)[0] == "Low"
    assert confidence.level_for(sig(disagree=True), TH)[0] == "Low"
    assert confidence.level_for(sig(sub="Needs triage"), TH)[0] == "Low"


def test_low_escalates_and_asks_for_missing_details():
    g = confidence.gate(sig(top1=0.1), TH, "Nothing works, please help")
    assert g["level"] == "Low"
    assert g["fallback"]["to"] == "L2 Identity"
    assert set(g["fallback"]["ask_for"]) == {"error code", "affected users", "environment"}
    g2 = confidence.gate(sig(top1=0.1), TH, "Prod order service fails with ORA-12519 for all users")
    assert g2["fallback"]["ask_for"] == ["screenshot of the error", "steps already tried"]


def test_p1_always_requires_human_review():
    g = confidence.gate(sig(priority="P1"), TH, "x")
    assert g["level"] == "High" and g["human_review_required"]
    assert g["banner"].startswith("P1: human review required")


def test_medium_banner():
    assert confidence.gate(sig(agree=1), TH, "x")["banner"] == "Verify before applying."


def test_retrieval_second_opinion_needs_two_of_top_three():
    sims = [{"score": 0.9, "category": "Network", "id": "a"}, {"score": 0.8, "category": "Network", "id": "b"},
            {"score": 0.7, "category": "Access", "id": "c"}]
    assert confidence.retrieval_opinion(sims, 0.35) == "Network"
    assert confidence.retrieval_opinion(sims[:1], 0.35) is None
