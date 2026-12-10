"""FR-02, FR-07 hybrid retriever. Owner: C.

Pre-filter rows by metadata (pandas mask) -> BM25 top 50 + dense cosine top 50
-> reciprocal rank fusion -> boost same affected service -> rerank the top 20.

Dense encoder: bge-small-en-v1.5 when it can be loaded, otherwise an LSA
encoder (TF-IDF -> TruncatedSVD, 256-dim) fitted on the index. Reranker: the
ms-marco cross-encoder when it can be loaded, otherwise a feature-based
logistic-regression reranker trained on duplicate_group_id labels from the
train split. The active backends are recorded in every analysis.

    python -m app.retriever   # build index, tune fusion on val, train reranker
"""
from __future__ import annotations

import json
import math
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from app import config
from app.redact import redact

# ------------------------------------------------------------------ text utils
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.:][a-z0-9]+)*")
STOPWORDS = set("""a an the and or but if to of in on at for from by with without is are was were be been being
it its this that these those i me my we our you your he she they them his her their there here as so not no
do does did doing have has had having can could would should will just also too very really than then when
while please pls thanks thank hi hello hey dear team regards cheers best am pm today since again still same
after before about into out up down over under any all some get got""".split())

_ERROR_PATTERNS = [
    re.compile(r"\b[A-Z]{2,}[-_]?\d{3,}\b"),                     # AADSTS50173, ORA-12519, FRM-92101, SSPR_009
    re.compile(r"\b0x[0-9A-Fa-f]{8}\b"),                          # 0x80070005
    re.compile(r"\b(?:error|code|http|smtp)\s*\d{3,5}\b", re.I),   # error 18456, HTTP 503, SMTP 535
    re.compile(r"\b5\d\d\s+\d\.\d\.\d+\b"),                        # 554 5.2.2
    re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+){2,}\b"),          # TSV_TNEW_PAGE_ALLOC_FAILED
    re.compile(r"\bNET::ERR_[A-Z_]+\b"),
    re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+(?:Exception|BackOff)\b"),  # SendAsDeniedException
    re.compile(r"\bE(?:TIMEDOUT|CONNREFUSED|CONNRESET)\b"),
]
# Accept case variants only for recognizable diagnostic formats. Free-form
# uppercase identifiers still use the stricter patterns above.
_KNOWN_CODES = re.compile(
    r"\b(?:AADSTS\d{3,}|(?:ORA|FRM)-\d{3,}|SSPR_\d{3,}|"
    r"NET::ERR_[A-Z_]+|E(?:TIMEDOUT|CONNREFUSED|CONNRESET)|0x[0-9a-f]{8})\b", re.I)
_NON_DIAGNOSTIC_ID = re.compile(r"(?:EMP|INC|KB)[-_]?\d+", re.I)
_ENV = re.compile(r"\b(prod|production|uat|dev|staging|test env)\b", re.I)
_SCOPE = re.compile(r"\b(everyone|all users|whole|team|users|customers|only me|just me|just my|only my|"
                    r"people|department|office|floor|nobody|colleagues)\b", re.I)


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text.lower()):
        if t in STOPWORDS or len(t) < 2:
            continue
        toks.append(t)
        if any(c in t for c in "-_.:"):
            toks += [p for p in re.split(r"[-_.:]", t) if len(p) > 1 and p not in STOPWORDS]
    return toks


def extract_error_codes(text: str) -> set[str]:
    out = {m.group().lower() for m in _KNOWN_CODES.finditer(text)}
    for p in _ERROR_PATTERNS:
        for m in p.findall(text):
            if _NON_DIAGNOSTIC_ID.fullmatch(m):
                continue
            out.add(re.sub(r"\s+", "", m.lower()))
    return out


def mentions_environment(text: str) -> bool:
    return bool(_ENV.search(text))


def mentions_scope(text: str) -> bool:
    return bool(_SCOPE.search(text))


def doc_text(t: dict) -> str:
    """Index text for a historical ticket: title + long summary + resolution."""
    return redact(f"{t['title']}. {t.get('long_summary', '')} {t.get('resolution_notes', '')}").text


# ------------------------------------------------------------------ dense encoder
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


# ------------------------------------------------------------------ rerankers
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
        with open(config.RERANKER_PKL, "rb") as fh:
            return pickle.load(fh)
    return None


# ------------------------------------------------------------------ retriever
@dataclass
class QueryInfo:
    text: str
    title: str
    tokens: list[str]
    title_tokens: set[str]
    errors: set[str]
    service: Optional[str] = None
    app: Optional[str] = None
    env: Optional[str] = None
    category: Optional[str] = None


@dataclass
class Candidate:
    idx: int
    bm25: float = 0.0
    bm25_rank: Optional[int] = None
    dense: float = 0.0
    dense_rank: Optional[int] = None
    rrf: float = 0.0
    rerank: Optional[float] = None
    features: dict = field(default_factory=dict)


class Retriever:
    def __init__(self, docs: list[dict], kb_docs: list[dict], encoder: Encoder):
        self.docs = docs
        self.kb_docs = kb_docs
        self.encoder = encoder
        self.reranker = None
        self._prepare()

    # ---------------------------------------------------------------- build
    @classmethod
    def build(cls, docs: list[dict], kb_docs: Optional[list[dict]] = None,
              backend: str = config.DENSE_BACKEND) -> "Retriever":
        kb_docs = kb_docs if kb_docs is not None else load_kb()
        enc = Encoder(backend)
        texts = [doc_text(d) for d in docs]
        enc.fit(texts + [k["text"] for k in kb_docs])
        r = cls(docs, kb_docs, enc)
        r.emb = enc.encode_docs(texts)
        r.kb_emb = enc.encode_docs([k["text"] for k in kb_docs]) if kb_docs else np.zeros((0, 1))
        return r

    def _prepare(self) -> None:
        self.ids = [d["ticket_id"] for d in self.docs]
        self.id_to_idx = {d: i for i, d in enumerate(self.ids)}
        self.texts = [doc_text(d) for d in self.docs]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self.doc_errors = [extract_error_codes(f"{d['title']} {d['description']} {d.get('long_summary', '')}")
                           for d in self.docs]
        self.doc_title_tokens = [set(tokenize(d["title"])) for d in self.docs]
        self.doc_token_sets = [set(tokenize(t)) for t in self.texts]
        self.meta = pd.DataFrame([{
            "category": d["category"], "application": d["application"], "status": d["status"],
            "assignment_group": d["assignment_group"], "environment": d["environment"],
            "created_at": pd.Timestamp(d["created_at"]),
        } for d in self.docs])
        # Gazetteer: application / service mentions -> affected service.
        app_service: dict[str, dict[str, int]] = {}
        for d in self.docs:
            app_service.setdefault(d["application"].lower(), {}).setdefault(d["affected_service"], 0)
            app_service[d["application"].lower()][d["affected_service"]] += 1
        self.app_to_service = {a: max(c, key=c.get) for a, c in app_service.items() if a != "unknown"}
        self.app_names = {d["application"].lower(): d["application"] for d in self.docs}
        self.service_names = {d["affected_service"].lower(): d["affected_service"] for d in self.docs}
        aliases = sorted(set(self.app_to_service) | set(self.service_names), key=len, reverse=True)
        self._alias_re = re.compile(r"\b(" + "|".join(re.escape(a) for a in aliases if len(a) > 2) + r")\b", re.I)
        self.kb_by_id = {k["id"]: k for k in self.kb_docs}
        self.kb_bm25 = BM25Okapi([tokenize(k["text"]) for k in self.kb_docs]) if self.kb_docs else None

    def save(self, path: Path = config.INDEX_PKL) -> None:
        np.save(config.EMBEDDINGS_NPY, self.emb)
        state = {"docs": self.docs, "kb_docs": self.kb_docs, "encoder": self.encoder, "kb_emb": self.kb_emb}
        with open(path, "wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path: Path = config.INDEX_PKL) -> "Retriever":
        with open(path, "rb") as fh:
            st = pickle.load(fh)
        r = cls(st["docs"], st["kb_docs"], st["encoder"])
        r.emb = np.load(config.EMBEDDINGS_NPY)
        r.kb_emb = st["kb_emb"]
        return r

    # ---------------------------------------------------------------- query
    def query_info(self, title: str, description: str, application: Optional[str] = None,
                   service: Optional[str] = None, environment: Optional[str] = None,
                   category: Optional[str] = None) -> QueryInfo:
        text = redact(f"{title}\n{description}").text
        app = application
        if application and not service:
            service = self.app_to_service.get(application.lower())
        if not service:
            for m in self._alias_re.finditer(text):
                a = m.group(1).lower()
                if a in self.app_to_service:
                    app = app or self.app_names.get(a)
                    service = self.app_to_service[a]
                    break
                if a in self.service_names:
                    service = self.service_names[a]
                    break
        return QueryInfo(text=text, title=title, tokens=tokenize(text), title_tokens=set(tokenize(title)),
                         errors=extract_error_codes(f"{title} {description}"), service=service, app=app,
                         env=environment, category=category)

    def _mask(self, filters: Optional[dict], exclude: Optional[set]) -> np.ndarray:
        m = np.ones(len(self.docs), dtype=bool)
        if filters:
            for k in ("category", "application", "status", "assignment_group", "environment"):
                v = filters.get(k)
                if v:
                    m &= (self.meta[k].str.lower() == str(v).lower()).to_numpy()
            if filters.get("date_from"):
                m &= (self.meta["created_at"] >= pd.Timestamp(filters["date_from"]).tz_localize(None)).to_numpy()
            if filters.get("date_to"):
                m &= (self.meta["created_at"] <= pd.Timestamp(filters["date_to"]).tz_localize(None)).to_numpy()
        if exclude:
            for tid in exclude:
                i = self.id_to_idx.get(tid)
                if i is not None:
                    m[i] = False
        return m

    def candidates(self, q: QueryInfo, filters: Optional[dict] = None, exclude: Optional[set] = None,
                   th: Optional[dict] = None) -> list[Candidate]:
        th = th or config.load_thresholds()
        mask = self._mask(filters, exclude)
        if not mask.any():
            return []
        bm = np.asarray(self.bm25.get_scores(q.tokens)) if q.tokens else np.zeros(len(self.docs))
        bm = np.where(mask, bm, -np.inf)
        qv = self.encoder.encode_query(q.text)
        dn = self.emb @ qv
        dn = np.where(mask, dn, -np.inf)
        cands: dict[int, Candidate] = {}
        n_ok = int(mask.sum())
        for rank, i in enumerate(np.argsort(-bm)[: min(config.BM25_TOP, n_ok)], 1):
            if bm[i] <= 0:
                break
            c = cands.setdefault(int(i), Candidate(int(i)))
            c.bm25, c.bm25_rank = float(bm[i]), rank
        for rank, i in enumerate(np.argsort(-dn)[: min(config.DENSE_TOP, n_ok)], 1):
            c = cands.setdefault(int(i), Candidate(int(i)))
            c.dense, c.dense_rank = float(dn[i]), rank
        k = config.RRF_K
        for c in cands.values():
            if c.dense_rank is None:
                c.dense = float(dn[c.idx])
            if c.bm25_rank is None:
                c.bm25 = float(max(bm[c.idx], 0.0))
            c.rrf = (th["w_bm25"] / (k + c.bm25_rank) if c.bm25_rank else 0.0) + \
                    (th["w_dense"] / (k + c.dense_rank) if c.dense_rank else 0.0)
            if q.service and self.docs[c.idx]["affected_service"] == q.service:
                c.rrf += th["service_boost"]
        return sorted(cands.values(), key=lambda c: -c.rrf)

    def _features(self, q: QueryInfo, cands: list[Candidate]) -> np.ndarray:
        if not cands:
            return np.zeros((0, len(FEATURES)))
        max_rrf = max(c.rrf for c in cands) or 1.0
        max_bm = max(c.bm25 for c in cands) or 1.0
        qset = set(q.tokens)
        support = self.encoder.vocab_ratio(q.text)
        k1 = getattr(self.bm25, "k1", 1.5)
        # Words never seen in the index are the most distinctive of all: give them the df=0 IDF.
        unseen_idf = math.log((len(self.docs) + 0.5) / 0.5)
        q_idf = {t: max(self.bm25.idf.get(t, unseen_idf), 0.0) for t in qset}
        bm_ceiling = sum(q_idf.values()) * (k1 + 1) or 1.0
        q_idf_total = sum(q_idf.values()) or 1.0
        rows = []
        for c in cands:
            d = self.docs[c.idx]
            de = self.doc_errors[c.idx]
            tt = self.doc_title_tokens[c.idx]
            f = {
                "rrf_norm": c.rrf / max_rrf,
                "bm25_norm": c.bm25 / max_bm if max_bm > 0 else 0.0,
                # An LSA cosine computed on a mostly out-of-vocabulary query is not evidence.
                "dense_cos": c.dense * support,
                "bm25_rr": 1.0 / c.bm25_rank if c.bm25_rank else 0.0,
                "dense_rr": 1.0 / c.dense_rank if c.dense_rank else 0.0,
                "same_service": 1.0 if q.service and d["affected_service"] == q.service else 0.0,
                "service_known": 1.0 if q.service else 0.0,
                "error_match": 1.0 if q.errors & de else 0.0,
                "error_conflict": 1.0 if (q.errors and de and not q.errors & de) else 0.0,
                "title_jaccard": len(q.title_tokens & tt) / max(1, len(q.title_tokens | tt)),
                "same_app": 1.0 if q.app and d["application"].lower() == q.app.lower() else 0.0,
                "both_ranked": 1.0 if (c.bm25_rank and c.dense_rank) else 0.0,
                "bm25_abs": min(1.0, c.bm25 / bm_ceiling),
                "q_coverage": len(qset & self.doc_token_sets[c.idx]) / max(1, len(qset)),
                "d_title_coverage": len(tt & qset) / max(1, len(tt)),
                "jaccard": len(qset & self.doc_token_sets[c.idx]) / max(1, len(qset | self.doc_token_sets[c.idx])),
                # share of the query's distinctive (high-IDF) words the candidate does not contain
                "q_missing_idf": sum(v for t, v in q_idf.items() if t not in self.doc_token_sets[c.idx]) / q_idf_total,
            }
            c.features = f
            rows.append([f[n] for n in FEATURES])
        return np.asarray(rows, dtype=np.float64)

    def rerank(self, q: QueryInfo, cands: list[Candidate]) -> list[Candidate]:
        top = cands[: config.RERANK_TOP]
        X = self._features(q, top)
        if self.reranker is None:
            for c in top:
                c.rerank = c.features["rrf_norm"]
        elif isinstance(self.reranker, FeatureReranker):
            for c, s in zip(top, self.reranker.score(X)):
                c.rerank = float(s)
        else:
            scores = self.reranker.score_pairs(q.text, [self.texts[c.idx] for c in top])
            for c, s in zip(top, scores):
                c.rerank = float(s)
        return sorted(top, key=lambda c: -c.rerank)

    def search(self, q: QueryInfo, filters: Optional[dict] = None, k: int = config.RETURN_TOP,
               mode: str = "hybrid_rerank", exclude: Optional[set] = None, th: Optional[dict] = None) -> list[dict]:
        th = th or config.load_thresholds()
        if mode == "bm25":
            th = {**th, "w_dense": 0.0, "service_boost": 0.0}
        elif mode == "dense":
            th = {**th, "w_bm25": 0.0, "service_boost": 0.0}
        cands = self.candidates(q, filters, exclude, th)
        if mode in ("bm25", "dense"):
            cands = [c for c in cands if (c.bm25_rank if mode == "bm25" else c.dense_rank)]
        if mode == "hybrid_rerank":
            ranked = self.rerank(q, cands)
        else:
            self._features(q, cands[: max(k, config.RERANK_TOP)])
            ranked = cands
            mx = max((c.rrf for c in ranked), default=1.0) or 1.0
            for c in ranked:
                c.rerank = c.rrf / mx
        return [self._result(q, c, rank, th) for rank, c in enumerate(ranked[:k], 1)]

    def _result(self, q: QueryInfo, c: Candidate, rank: int, th: dict) -> dict:
        d = self.docs[c.idx]
        f = c.features or {}
        reasons = []
        if f.get("same_service"):
            reasons.append(f"same service ({d['affected_service']})")
        shared = q.errors & self.doc_errors[c.idx]
        if shared:
            codes = [e for e in re.findall(r"\S+", f"{d['title']} {d['description']}")
                     if re.sub(r"\W", "", e.lower()) in {re.sub(r"\W", "", s) for s in shared}]
            reasons.append(f"error {codes[0].strip('.,()') if codes else sorted(shared)[0]}")
        if f.get("same_app") and not f.get("same_service"):
            reasons.append(f"same application ({d['application']})")
        if c.bm25_rank and c.bm25_rank <= 3:
            reasons.append("shared keywords")
        if c.dense_rank and c.dense_rank <= 3:
            reasons.append("similar meaning")
        if f.get("error_conflict"):
            reasons.append("different error code")
        score = float(c.rerank if c.rerank is not None else 0.0)
        return {
            "id": d["ticket_id"], "score": round(score, 4),
            "is_duplicate": score >= th["dup_threshold"],
            "match_reason": " + ".join(reasons) if reasons else "related wording",
            "status": d["status"], "excerpt": d.get("short_summary", ""),
            "title": d["title"], "short_summary": d.get("short_summary", ""),
            "category": d["category"], "subcategory": d["subcategory"], "priority": d["priority"],
            "affected_service": d["affected_service"], "application": d["application"],
            "kb_id": d.get("kb_id"), "resolution_notes": d.get("resolution_notes", ""),
            "restricted": d.get("restricted", False), "created_at": d["created_at"],
            "assignment_group": d["assignment_group"], "duplicate_group_id": d.get("duplicate_group_id"),
            "ranks": {"final": rank, "bm25": c.bm25_rank, "dense": c.dense_rank,
                      "rrf": round(c.rrf, 5)},
        }

    def search_kb(self, q: QueryInfo, similar: list[dict], k: int = config.TOP_KB_FOR_RAG,
                  th: Optional[dict] = None) -> list[dict]:
        if not self.kb_docs:
            return []
        th = th or config.load_thresholds()
        kk = config.RRF_K
        bm = np.asarray(self.kb_bm25.get_scores(q.tokens)) if q.tokens else np.zeros(len(self.kb_docs))
        dn = self.kb_emb @ self.encoder.encode_query(q.text)
        score = np.zeros(len(self.kb_docs))
        for rank, i in enumerate(np.argsort(-bm)[:10], 1):
            if bm[i] > 0:
                score[i] += th["w_bm25"] / (kk + rank)
        for rank, i in enumerate(np.argsort(-dn)[:10], 1):
            score[i] += th["w_dense"] / (kk + rank)
        idx = {kd["id"]: i for i, kd in enumerate(self.kb_docs)}
        for s in similar[:5]:  # resolved neighbours vote for their KB article
            if s.get("kb_id") in idx:
                score[idx[s["kb_id"]]] += s["score"] * 2.0 / (kk + 1)
        order = np.argsort(-score)[:k]
        mx = score[order[0]] if len(order) and score[order[0]] > 0 else 1.0
        out = []
        for i in order:
            kd = self.kb_docs[i]
            out.append({"id": kd["id"], "title": kd["title"], "score": round(float(score[i] / mx), 4),
                        "excerpt": kd["cause"], "steps": kd["steps"]})
        return out


# ------------------------------------------------------------------ KB loading
def load_kb(kb_dir: Path = config.KB_DIR) -> list[dict]:
    out = []
    for p in sorted(kb_dir.glob("KB-*.md")):
        md = p.read_text()
        title = re.search(r"^# (KB-\d+): (.+)$", md, re.M)
        cause = re.search(r"## Cause\n(.+?)\n\n", md, re.S)
        steps = re.findall(r"^\d+\. (.+)$", re.search(r"## Resolution\n(.+?)\n\n", md, re.S).group(1), re.M)
        cat = re.search(r"\*\*Category:\*\* (.+)$", md, re.M)
        out.append({"id": title.group(1), "title": title.group(2), "cause": cause.group(1).strip() if cause else "",
                    "steps": steps, "category": cat.group(1).split(" / ")[0] if cat else "",
                    "text": re.sub(r"[#*_`-]", " ", md)})
    return out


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
    train = json.loads((config.SPLITS / "train.json").read_text())
    val = json.loads((config.SPLITS / "val.json").read_text())
    th = dict(config.DEFAULT_THRESHOLDS)
    if config.THRESHOLDS_JSON.exists():
        th.update(json.loads(config.THRESHOLDS_JSON.read_text()))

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
    rr = load_reranker("auto") if config.RERANK_BACKEND in ("auto", "cross-encoder") else None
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
    config.THRESHOLDS_JSON.write_text(json.dumps(th, indent=2))

    print("5/5 building the serving index over train + val")
    r = Retriever.build(train + val)
    r.save()
    print(f"  {len(r.docs)} tickets, {len(r.kb_docs)} KB articles -> {config.INDEX_PKL.relative_to(config.ROOT)}")


if __name__ == "__main__":
    # Run via the importable module so pickled classes resolve as app.retriever.*, not __main__.*
    from app.retriever import main as _main

    _main()
