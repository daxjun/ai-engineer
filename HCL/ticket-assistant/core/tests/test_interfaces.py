"""The shared contract: fixtures satisfy it, and the checkers catch broken outputs."""
import copy

from core import config
from core.interfaces import check_classification, check_gate, check_kb, check_similar
from core.samples import SCENARIO_NAMES, closest_scenario, load_fixture, scenarios
from core.schemas import Analysis


def test_fixtures_present_and_valid():
    sc = scenarios()
    assert set(sc) == set(SCENARIO_NAMES)
    for name, s in sc.items():
        assert check_classification([s["classification"]]) == [], name
        assert check_similar(s["similar"]) == [], name
        assert check_kb(s["kb"]) == [], name
    Analysis.model_validate(load_fixture("analysis_example.json"))


def test_sample_tickets_cover_every_scenario_reference():
    ids = {t["ticket_id"] for t in load_fixture("sample_tickets.json")}
    for s in scenarios().values():
        assert {x["id"] for x in s["similar"]} <= ids


def test_checkers_catch_contract_breaks():
    good = scenarios()["sso_duplicate"]
    bad_cls = copy.deepcopy(good["classification"])
    bad_cls["subcategory"]["label"] = "VPN"  # not under Access
    bad_cls["priority"]["confidence"] = 1.7
    errs = check_classification([bad_cls])
    assert any("not under" in e for e in errs) and any("probability" in e for e in errs)

    bad_sim = copy.deepcopy(good["similar"][:3])
    del bad_sim[0]["match_reason"]
    for x, score in zip(bad_sim, (0.2, 0.9, 0.5)):  # not best-first
        x["score"] = score
    errs = check_similar(bad_sim)
    assert any("match_reason" in e for e in errs) and any("sorted" in e for e in errs)

    assert check_gate({"level": "Low", "reasons": [], "fallback": None, "banner": None,
                       "human_review_required": False})


def test_closest_scenario_routing():
    assert closest_scenario("SAP login fails after my password change")["ticket"]["title"].startswith("Can't sign in")
    assert closest_scenario("nothing works, help")["ticket"]["title"].startswith("nothing works")


def test_thresholds_merge_per_owner():
    th = config.load_thresholds()
    assert set(config.DEFAULT_CONFIDENCE) | set(config.DEFAULT_RETRIEVAL_PARAMS) <= set(th)
