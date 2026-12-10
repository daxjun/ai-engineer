"""Record core/fixtures/ from the real pipeline. Owner: backend member.

    python run.py fixtures       # after `python run.py train retrieval-build tune`

Runs the real classifier, retriever and RAG on three scenario tickets and saves
each module's output, so members can develop against real shapes without the
other modules. Also refreshes frontend/src/mock/analysis.json. Re-run it after
changing core/interfaces.py or core/schemas.py, and commit the result.
"""
from __future__ import annotations

import json

from core import config
from core.interfaces import check_classification, check_kb, check_similar
from core.redact import redact
from core.schemas import TicketIn

SCENARIOS = {
    "sso_duplicate": {
        "title": "Can't sign in to SAP after password change",
        "description": "Hi team,\nsince I changed my password this morning SAP keeps showing AADSTS50173. Other apps "
                       "work fine, only SAP. I am blocked from approving invoices today.\nThanks,\nPriya",
    },
    "p1_outage": {
        "title": "Tax API failing - connection timed out",
        "description": "Dear Support,\nThe Tax API job fails every run with a connection timeout. Orders are queuing "
                       "up. The vendor announced new IP ranges last week. Hundreds of users are affected, it looks "
                       "like an outage. Urgent - business critical.",
    },
    "vague": {
        "title": "nothing works since morning",
        "description": "my computer is not ok, nothing opens since this morning. please help asap",
    },
}


def _dump(name: str, obj) -> None:
    path = config.FIXTURES / name
    path.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"  wrote {path.relative_to(config.ROOT)}")


def main() -> None:
    from backend.pipeline import Resources, analyze

    ready = config.artifacts_ready()
    if not (ready["classification"] and ready["retrieval"]):
        raise SystemExit("fixtures are recorded from the real models: run `python run.py train retrieval-build` first")
    res = Resources.load()
    th = config.load_thresholds()
    config.FIXTURES.mkdir(parents=True, exist_ok=True)
    out, ids, kb_ids = {}, set(), set()
    for name, t in SCENARIOS.items():
        title, desc = redact(t["title"]).text, redact(t["description"]).text
        cls = res.classifier.predict([f"{title}\n{desc}"])[0]
        q = res.retriever.query_info(title, desc, category=cls["category"]["label"])
        similar = res.retriever.search(q, k=config.RERANK_TOP, th=th)
        kb = res.retriever.search_kb(q, similar, th=th)
        errs = check_classification([cls]) + check_similar(similar) + check_kb(kb)
        if errs:
            raise SystemExit(f"{name}: module output breaks the contract: {errs[:5]}")
        out[name] = {"ticket": t, "classification": cls, "similar": similar, "kb": kb}
        ids |= {s["id"] for s in similar}
        kb_ids |= {k["id"] for k in kb} | {s["kb_id"] for s in similar if s.get("kb_id")}
        a, _ = analyze(TicketIn(**t), res, th)
        print(f"  {name:14s} -> {cls['category']['label']} / {cls['priority']['label']}, "
              f"top match {similar[0]['id']} ({similar[0]['score']:.2f}), {a.recommendation.overall_confidence}")
        if name == "sso_duplicate":
            analysis = a.model_dump(mode="json")
    _dump("scenarios.json", out)
    _dump("sample_tickets.json", sorted((d for d in res.retriever.docs if d["ticket_id"] in ids),
                                         key=lambda d: d["ticket_id"]))
    _dump("kb_docs.json", [k for k in res.retriever.kb_docs if k["id"] in kb_ids])
    _dump("analysis_example.json", analysis)
    mock = config.ROOT / "frontend" / "src" / "mock" / "analysis.json"
    mock.write_text(json.dumps(analysis, indent=4, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"  wrote {mock.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
