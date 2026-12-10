"""Dense encoders. Owner: retrieval.

bge-small-en-v1.5 (sentence-transformers) when it can be loaded, otherwise an
LSA encoder (TF-IDF -> TruncatedSVD) fitted on the index.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from core import config


class Encoder:
    def __init__(self, backend: str = config.DENSE_BACKEND):
        self.requested = backend
        self.name = "none"
        self.model = None
        self.lsa = None
        if backend in ("auto", "bge"):
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(config.DENSE_MODEL, device="cpu")
                self.name = config.DENSE_MODEL.split("/")[-1]
            except Exception as e:  # no torch, no network, no cached model
                if backend == "bge":
                    raise
                self.load_error = f"{type(e).__name__}: {str(e)[:120]}"
        if self.model is None:
            self.name = f"lsa-{config.LSA_DIM}"

    @property
    def is_lsa(self) -> bool:
        return self.model is None

    def fit(self, texts: list[str]) -> "Encoder":
        if self.is_lsa:
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, stop_words="english")
            X = vec.fit_transform(texts)
            k = max(2, min(config.LSA_DIM, X.shape[0] - 1, X.shape[1] - 1))
            svd = TruncatedSVD(n_components=k, random_state=config.SEED).fit(X)
            self.lsa = (vec, svd)
            self.name = f"lsa-{k}"
        return self

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        if self.is_lsa:
            vec, svd = self.lsa
            return normalize(svd.transform(vec.transform(texts))).astype(np.float32)
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)

    def vocab_ratio(self, text: str) -> float:
        """Share of the query's words the encoder can represent (LSA only knows its fitted vocabulary)."""
        if not self.is_lsa:
            return 1.0
        vec, _ = self.lsa
        words = [w for w in vec.build_analyzer()(text) if " " not in w]
        return sum(1 for w in words if w in vec.vocabulary_) / len(words) if words else 0.0

    def encode_query(self, text: str) -> np.ndarray:
        if self.is_lsa:
            return self.encode_docs([text])[0]
        return np.asarray(self.model.encode([config.BGE_QUERY_PREFIX + text], normalize_embeddings=True)[0],
                          dtype=np.float32)

    def __getstate__(self):  # never pickle a torch model; reload it by name
        d = dict(self.__dict__)
        d["model"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if not d.get("lsa") and d.get("requested") in ("auto", "bge"):
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(config.DENSE_MODEL, device="cpu")
            except Exception:
                self.model = None
