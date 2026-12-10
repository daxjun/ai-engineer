"""Build and tune the retrieval layer. Owner: retrieval.

    python -m retrieval          # same as: python run.py retrieval-build

1. build a train-only index (no leakage from validation)
2. tune BM25/dense fusion weights and the service boost on validation (MRR@5)
3. train the feature reranker on train queries (skipped when the cross-encoder loads)
4. tune the duplicate-flag threshold on validation (precision >= 0.9)
5. build the serving index over train + validation

Writes artifacts/index.pkl, embeddings.npy, reranker.pkl and retrieval_params.json.
It needs only data/splits and data/kb: no classifier, no RAG.
"""
from __future__ import annotations

import json
import pickle

import numpy as np

from core import config
from retrieval.index import Retriever
from retrieval.rerankers import CrossEncoderReranker, FeatureReranker, load_reranker

# ------------------------------------------------------------------ evaluation helpers
def rank_metrics(results: list[dict], group: str, k: int = 5) -> dict:
    hits = [r["duplicate_group_id"] == group for r in results[:k]]
    first = next((i for i, h in enumerate(hits, 1) if h), None)
    return {"hit": 1.0 if first else 0.0, "rr": 1.0 / first if first else 0.0, "p": sum(hits) / k}


def evaluate(r: Retriever, queries: list[dict], mode: str, th: dict, exclude_self: bool = False) -> dict:
    hit = rr = p = 0.0
    n = 0
    for t in queries:
        if not (t.get("duplicate_group_id") or "").startswith("T"):
            continue
        q = r.query_info(t["title"], t["description"])
        res = r.search(q, k=5, mode=mode, th=th, exclude={t["ticket_id"]} if exclude_self else None)
        m = rank_metrics(res, t["duplicate_group_id"])
        hit, rr, p, n = hit + m["hit"], rr + m["rr"], p + m["p"], n + 1
    return {"recall@5": hit / n, "mrr@5": rr / n, "p@5": p / n, "n": n}


HARD_NEGATIVE_WEIGHT = 5.0


def train_reranker(r: Retriever, train: list[dict], th: dict) -> FeatureReranker:
    X, y, w = [], [], []
    for t in train:
        q = r.query_info(t["title"], t["description"])
        cands = r.candidates(q, exclude={t["ticket_id"]}, th=th)[: config.RERANK_TOP]
        F = r._features(q, cands)
        g = t.get("duplicate_group_id")
        # Queries without any true duplicate (hard negatives, general requests) are rare but are
        # exactly the cases where a confident wrong match hurts, so their pairs count more.
        no_dup = not (g or "").startswith("T")
        for c, row in zip(cands, F):
            X.append(row)
            y.append(1 if g and r.docs[c.idx].get("duplicate_group_id") == g else 0)
            w.append(HARD_NEGATIVE_WEIGHT if no_dup else 1.0)
    X, y, w = np.asarray(X), np.asarray(y), np.asarray(w)
    print(f"  reranker training pairs: {len(y)} ({int(y.sum())} positive, "
          f"{int((w > 1).sum())} from queries with no true duplicate)")
    return FeatureReranker().fit(X, y, w)


def tune_dup_threshold(r: Retriever, val: list[dict], th: dict, target_precision: float = 0.9) -> float:
    scores, labels = [], []
    for t in val:
        q = r.query_info(t["title"], t["description"])
        for res in r.search(q, k=5, th=th):
            scores.append(res["score"])
            g = t.get("duplicate_group_id")
            labels.append(1 if g and res["duplicate_group_id"] == g else 0)
    scores, labels = np.asarray(scores), np.asarray(labels)
    best_f1, best_t = -1.0, th["dup_threshold"]
    for cut in np.arange(0.3, 0.96, 0.025):
        sel = scores >= cut
        if sel.sum() == 0:
            continue
        prec = labels[sel].mean()
        rec = labels[sel].sum() / max(1, labels.sum())
        if prec >= target_precision:
            f1 = 2 * prec * rec / (prec + rec)
            if f1 > best_f1:
                best_f1, best_t = f1, float(round(cut, 3))
    return best_t


def main() -> None:
    train = json.loads((config.SPLITS / "train.json").read_text(encoding="utf-8"))
    val = json.loads((config.SPLITS / "val.json").read_text(encoding="utf-8"))
    th = config.load_thresholds()

    print("1/5 building train-only index (for tuning, no leakage from val)")
    r_train = Retriever.build(train)
    print(f"  dense encoder: {r_train.encoder.name}")

    print("2/5 tuning fusion weights on val (hybrid MRR@5)")
    best = None
    for wb in (0.5, 1.0, 1.5, 2.0):
        for wd in (0.5, 1.0, 1.5, 2.0):
            for boost in (0.0, 0.004, 0.008):
                cand = {**th, "w_bm25": wb, "w_dense": wd, "service_boost": boost}
                m = evaluate(r_train, val, "hybrid", cand)
                key = (round(m["mrr@5"], 4), m["recall@5"])
                if best is None or key > best[0]:
                    best = (key, wb, wd, boost)
    th.update(w_bm25=best[1], w_dense=best[2], service_boost=best[3])
    print(f"  w_bm25={best[1]} w_dense={best[2]} service_boost={best[3]} (val MRR@5={best[0][0]:.3f})")

    print("3/5 training reranker on train queries vs train index")
    rr = None
    if config.RERANK_BACKEND in ("auto", "cross-encoder"):
        try:
            rr = CrossEncoderReranker()
        except Exception:
            if config.RERANK_BACKEND == "cross-encoder":
                raise
    if isinstance(rr, CrossEncoderReranker):
        print(f"  using cross-encoder {rr.name}")
        r_train.reranker = rr
    else:
        fr = train_reranker(r_train, train, th)
        with open(config.RERANKER_PKL, "wb") as fh:
            pickle.dump(fr, fh)
        r_train.reranker = fr
        print(f"  saved feature reranker -> {config.RERANKER_PKL.relative_to(config.ROOT)}")
    m = evaluate(r_train, val, "hybrid_rerank", th)
    print(f"  val hybrid+rerank: Recall@5={m['recall@5']:.3f} MRR@5={m['mrr@5']:.3f} P@5={m['p@5']:.3f}")

    print("4/5 tuning duplicate-flag threshold on val (precision >= 0.9)")
    th["dup_threshold"] = tune_dup_threshold(r_train, val, th)
    print(f"  dup_threshold={th['dup_threshold']}")
    params = {k: th[k] for k in config.DEFAULT_RETRIEVAL_PARAMS}
    config.RETRIEVAL_PARAMS_JSON.write_text(json.dumps(params, indent=2), encoding="utf-8", newline="\n")
    print(f"  -> {config.RETRIEVAL_PARAMS_JSON.relative_to(config.ROOT)}")

    print("5/5 building the serving index over train + val")
    r = Retriever.build(train + val)
    r.save()
    print(f"  {len(r.docs)} tickets, {len(r.kb_docs)} KB articles -> {config.INDEX_PKL.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
