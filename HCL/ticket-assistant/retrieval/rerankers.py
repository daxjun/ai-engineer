"""Rerankers. Owner: retrieval.

The ms-marco cross-encoder when it can be loaded, otherwise a logistic
regression over retrieval features (FEATURES), trained by retrieval/build.py on
train-split duplicate labels.
"""
from __future__ import annotations

import pickle
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import config

FEATURES = ["rrf_norm", "bm25_norm", "dense_cos", "bm25_rr", "dense_rr", "same_service", "service_known",
            "error_match", "error_conflict", "title_jaccard", "same_app", "both_ranked",
            # absolute similarity: the top hit of an unrelated query should still look weak
            "bm25_abs", "q_coverage", "d_title_coverage", "jaccard", "q_missing_idf"]


class FeatureReranker:
    name = "feature-lr"

    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000,
                                                                         class_weight="balanced"))

    def fit(self, X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> "FeatureReranker":
        self.model.fit(X, y, logisticregression__sample_weight=w)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class CrossEncoderReranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=256)
        self.name = config.RERANK_MODEL.split("/")[-1]

    def score_pairs(self, query: str, docs: list[str]) -> np.ndarray:
        logits = np.asarray(self.model.predict([(query, d) for d in docs]), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-logits))


def load_reranker(backend: str = config.RERANK_BACKEND):
    if backend in ("auto", "cross-encoder"):
        try:
            return CrossEncoderReranker()
        except Exception:
            if backend == "cross-encoder":
                raise
    if backend in ("auto", "features") and config.RERANKER_PKL.exists():
        try:
            with open(config.RERANKER_PKL, "rb") as fh:
                return pickle.load(fh)
        except Exception as e:  # stale pickle from an older code layout
            print(f"warning: could not load {config.RERANKER_PKL.name} ({type(e).__name__}); "
                  "rebuild it with `python run.py retrieval-build`")
    return None
