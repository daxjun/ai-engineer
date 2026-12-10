"""Tune the confidence-gate thresholds on the validation split. Owner: RAG member.

    python -m rag.tune_confidence        # or: python run.py tune

This is the one integration step: it runs the full pipeline (classifier ->
retriever -> RAG) over the validation tickets, so it needs the classification and
retrieval artifacts. It writes only artifacts/confidence_thresholds.json.

Signals are always computed from the design's starting confidence values, so
the result does not depend on what an earlier tuning run left behind.
"""
from __future__ import annotations

import json

from core import config
from rag.confidence import tune


def main() -> None:
    from backend.pipeline import Resources, analyze_dict
    from retrieval import Retriever, load_reranker

    ready = config.artifacts_ready()
    missing = [m for m in ("data", "classification", "retrieval") if not ready[m]]
    if missing:
        raise SystemExit(f"tune needs these modules built first: {', '.join(missing)} "
                         "(python run.py data json split train retrieval-build)")
    train = json.loads((config.SPLITS / "train.json").read_text(encoding="utf-8"))
    val = json.loads((config.SPLITS / "val.json").read_text(encoding="utf-8"))
    labels = {l["ticket_id"]: l for l in json.loads(config.LABELS_JSON.read_text(encoding="utf-8"))}
    th = {**config.DEFAULT_CONFIDENCE, **config.load_retrieval_params()}
    res = Resources.load()
    r_train = Retriever.build(train)  # val queries must not see val tickets
    r_train.reranker = load_reranker()
    res.retriever = r_train
    records = []
    for t in val:
        a = analyze_dict({"title": t["title"], "description": t["description"]}, res, th=th)
        top = a["similar_tickets_raw"][0] if a["similar_tickets_raw"] else None
        records.append({
            "sig": a["signals"], "kind": labels[t["ticket_id"]]["kind"],
            "top1_correct": bool(top and t.get("duplicate_group_id")
                                 and top.get("duplicate_group_id") == t["duplicate_group_id"]),
        })
    new = tune(records, th)
    print(f"tuned on {len(records)} validation tickets: " + json.dumps(new["_tuning"]))
    for k in ("high_cat_prob", "high_top1", "low_cat_prob", "low_top1"):
        print(f"  {k:14s} {th[k]:.2f} -> {new[k]:.2f}")
    out = {k: new[k] for k in config.DEFAULT_CONFIDENCE} | {"_tuning": new["_tuning"]}
    config.CONFIDENCE_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(f"  -> {config.CONFIDENCE_JSON.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
