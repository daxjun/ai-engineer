"""Retrieval module tests. Run alone: python -m pytest retrieval

The first group builds a small real index from core/fixtures/sample_tickets.json,
so it needs no data pipeline and no classifier.
"""
import pytest

from core import config
from core.interfaces import check_kb, check_similar
from core.samples import load_fixture, scenarios
from core.text import extract_error_codes
from retrieval import Retriever, tokenize


@pytest.fixture(scope="module")
def small_index():
    return Retriever.build(load_fixture("sample_tickets.json"), kb_docs=load_fixture("kb_docs.json"), backend="lsa")


def test_tokenize_keeps_error_codes_and_parts():
    toks = tokenize("ORA-12519 on the prod DB, AADSTS50173")
    assert "ora-12519" in toks and "12519" in toks and "aadsts50173" in toks
    assert "the" not in toks


def test_error_code_extraction():
    assert extract_error_codes("fails with AADSTS50173 and 0x80070005, HTTP 503") == {
        "aadsts50173", "0x80070005", "http503"}


def test_search_contract_and_duplicates(small_index):
    sc = scenarios()["sso_duplicate"]["ticket"]
    q = small_index.query_info(sc["title"], sc["description"])
    res = small_index.search(q, k=5, th=config.DEFAULT_THRESHOLDS)
    assert check_similar(res) == []
    assert res[0]["duplicate_group_id"] == "T07"
    assert "same service (Azure AD)" in res[0]["match_reason"]
    kb = small_index.search_kb(q, res, th=config.DEFAULT_THRESHOLDS)
    assert check_kb(kb) == [] and kb[0]["id"] == "KB-007"


def test_filters_and_exclude(small_index):
    q = small_index.query_info("VPN keeps disconnecting", "AnyConnect drops every few minutes")
    res = small_index.search(q, filters={"category": "Network"}, k=10, th=config.DEFAULT_THRESHOLDS)
    assert res and all(r["category"] == "Network" for r in res)
    top = res[0]["id"]
    res2 = small_index.search(q, filters={"category": "Network"}, k=10, exclude={top}, th=config.DEFAULT_THRESHOLDS)
    assert top not in {r["id"] for r in res2}


@pytest.mark.skipif(not config.INDEX_PKL.exists(), reason="run `python run.py retrieval-build` first")
def test_serving_index_matches_recorded_fixtures():
    from retrieval import load_reranker

    r = Retriever.load()
    r.reranker = load_reranker()
    for name, s in scenarios().items():
        q = r.query_info(s["ticket"]["title"], s["ticket"]["description"])
        res = r.search(q, k=config.RERANK_TOP)
        assert check_similar(res) == [], name
        assert res[0]["id"] == s["similar"][0]["id"], f"{name}: top match changed; re-record with run.py fixtures"
