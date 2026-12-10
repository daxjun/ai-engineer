"""Integration contract check: the real modules, wired together, honour core/interfaces.py.

`python run.py` runs this before starting the app, so a module that changes its
output shape is caught at integration time, with a message naming the module.
"""
import pytest

from core import config
from core.interfaces import check_classification, check_gate, check_kb, check_recommendation, check_similar
from core.redact import redact
from core.samples import scenarios
from core.schemas import Analysis, TicketIn

READY = config.artifacts_ready()


def _texts():
    return [(n, redact(s["ticket"]["title"]).text, redact(s["ticket"]["description"]).text)
            for n, s in scenarios().items()]


@pytest.mark.skipif(not READY["classification"], reason="classification not built")
def test_classification_contract():
    from classification import TicketClassifier

    clf = TicketClassifier.load()
    out = clf.predict([f"{t}\n{d}" for _, t, d in _texts()])
    assert check_classification(out) == [], "classification breaks core/interfaces.ClassificationResult"


@pytest.mark.skipif(not READY["retrieval"], reason="retrieval not built")
def test_retrieval_contract():
    from retrieval import Retriever, load_reranker

    r = Retriever.load()
    r.reranker = load_reranker()
    for name, t, d in _texts():
        q = r.query_info(t, d)
        sim = r.search(q, k=config.RERANK_TOP)
        assert check_similar(sim) == [], f"retrieval breaks SimilarTicketResult ({name})"
        assert check_kb(r.search_kb(q, sim)) == [], f"retrieval breaks KBResult ({name})"


@pytest.mark.skipif(not (READY["classification"] and READY["retrieval"]), reason="models not built")
def test_rag_contract_on_real_inputs():
    from backend.pipeline import Resources
    from rag import confidence, recommender

    res = Resources.load()
    th = config.load_thresholds()
    for name, t, d in _texts():
        cls = res.classifier.predict([f"{t}\n{d}"])[0]
        q = res.retriever.query_info(t, d)
        sim = res.retriever.search(q, k=config.RERANK_TOP, th=th)
        kbs = res.retriever.search_kb(q, sim, th=th)
        rec = recommender.recommend(t, d, sim, kbs, role="analyst")
        retrieved = {s["id"] for s in sim} | {k["id"] for k in kbs}
        assert check_recommendation(rec, retrieved) == [], f"rag recommender breaks the contract ({name})"
        gate = confidence.gate(confidence.signals(cls, sim, rec["llm_category"], th), th, f"{t}\n{d}")
        assert check_gate(gate) == [], f"rag confidence gate breaks the contract ({name})"


@pytest.mark.skipif(not (READY["classification"] and READY["retrieval"]), reason="models not built")
def test_end_to_end_analysis_matches_api_schema():
    from backend.pipeline import Resources, analyze

    res = Resources.load()
    for name, s in scenarios().items():
        a, _ = analyze(TicketIn(**s["ticket"]), res)
        Analysis.model_validate(a.model_dump())
        assert a.classification.category.label == s["classification"]["category"]["label"], name
