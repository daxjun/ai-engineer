"""Central configuration: paths, model names, starting thresholds, .env loading.

Part of the shared contract (core/). Every module imports from here instead of
hard-coding values. Each module writes only its own artifact files:

    classification -> artifacts/models.pkl
    retrieval      -> artifacts/index.pkl, embeddings.npy, reranker.pkl, retrieval_params.json
    rag            -> artifacts/confidence_thresholds.json, llm_cache.json
    backend        -> artifacts/app.db
"""
from __future__ import annotations

import json
import os
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SPLITS = DATA / "splits"
KB_DIR = DATA / "kb"
ARTIFACTS = ROOT / "artifacts"
EVAL_RESULTS = ROOT / "eval" / "results"

TEMPLATES_YAML = DATA / "templates.yaml"
RAW_TEXT = RAW / "tickets_raw.txt"
LABELS_JSON = RAW / "labels.json"
TICKETS_JSON = DATA / "tickets.json"
REJECTS_JSON = DATA / "rejects.json"

MODELS_PKL = ARTIFACTS / "models.pkl"
INDEX_PKL = ARTIFACTS / "index.pkl"
EMBEDDINGS_NPY = ARTIFACTS / "embeddings.npy"
RERANKER_PKL = ARTIFACTS / "reranker.pkl"
RETRIEVAL_PARAMS_JSON = ARTIFACTS / "retrieval_params.json"     # written by retrieval
CONFIDENCE_JSON = ARTIFACTS / "confidence_thresholds.json"        # written by rag
LLM_CACHE_JSON = ARTIFACTS / "llm_cache.json"
DB_PATH = Path(os.getenv("APP_DB", str(ARTIFACTS / "app.db")))
FIXTURES = ROOT / "core" / "fixtures"  # sample inputs/outputs so each module can run alone

# Backend stub mode: "auto" uses the real models when they are built and the
# fixtures otherwise; "1" always uses the fixtures; "0" never does.
BACKEND_STUB = os.getenv("BACKEND_STUB", "auto")

SEED = int(os.getenv("SEED", "42"))

# ---------------------------------------------------------------- models
# Dense encoder: "auto" tries bge-small and falls back to LSA if the model
# cannot be loaded (no network, no torch). "bge" forces bge, "lsa" forces LSA.
DENSE_BACKEND = os.getenv("DENSE_BACKEND", "auto")
DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LSA_DIM = int(os.getenv("LSA_DIM", "256"))

# Reranker: "auto" tries the cross-encoder and falls back to a feature-based
# logistic-regression reranker trained on duplicate_group_id labels.
RERANK_BACKEND = os.getenv("RERANK_BACKEND", "auto")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# LLM (LiteLLM model strings). Check the provider's current model list at 0:15.
LLM_MODEL = os.getenv("LLM_MODEL", "groq/llama-3.3-70b-versatile")
LLM_BACKUP_MODEL = os.getenv("LLM_BACKUP_MODEL", "gemini/gemini-2.0-flash")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))
# Set LLM_DISABLED=1 to force every non-LLM fallback (useful for demos without Wi-Fi).
LLM_DISABLED = os.getenv("LLM_DISABLED", "0") == "1"

# ---------------------------------------------------------------- retrieval
BM25_TOP = 50
DENSE_TOP = 50
RERANK_TOP = 20
RETURN_TOP = 5
RRF_K = 60
TOP_RESOLVED_FOR_RAG = 5
TOP_KB_FOR_RAG = 2
# A retrieved ticket below this rerank score is not evidence: the recommender will not cite it.
# (The design's starting Low threshold for the top-1 score.)
MIN_EVIDENCE_SCORE = float(os.getenv("MIN_EVIDENCE_SCORE", "0.35"))

# ---------------------------------------------------------------- thresholds
# Starting values from the design doc. Retrieval tunes its parameters on the
# validation split (retrieval_params.json); rag tunes the confidence thresholds
# (confidence_thresholds.json). load_thresholds() merges defaults + both files.
DEFAULT_RETRIEVAL_PARAMS = {
    "w_bm25": 1.0,
    "w_dense": 1.0,
    "service_boost": 0.004,
    "dup_threshold": 0.70,  # rerank score above which a match is flagged duplicate
}
DEFAULT_CONFIDENCE = {
    "high_cat_prob": 0.75,
    "high_top1": 0.60,
    "high_agree": 2,  # at least 2 of the top 3 tickets share a resolution
    "low_cat_prob": 0.45,
    "low_top1": 0.35,
}
DEFAULT_THRESHOLDS = {**DEFAULT_CONFIDENCE, **DEFAULT_RETRIEVAL_PARAMS}

PRIORITIES = ["P1", "P2", "P3", "P4"]
SLA_HOURS = {"P1": 4, "P2": 8, "P3": 24, "P4": 72}

MTTR_DIAGNOSIS_SHARE = 0.40  # assumed share of handling time spent on diagnosis
MTTR_REDUCTIONS = [0.30, 0.50, 0.70]  # sensitivity range, not a headline figure


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        return {}


def load_retrieval_params() -> dict:
    return {**DEFAULT_RETRIEVAL_PARAMS, **_read_json(RETRIEVAL_PARAMS_JSON)}


def load_confidence() -> dict:
    return {**DEFAULT_CONFIDENCE, **_read_json(CONFIDENCE_JSON)}


def load_thresholds() -> dict:
    """Everything the pipeline needs: defaults, then retrieval's and rag's tuned values."""
    return {**load_confidence(), **load_retrieval_params()}


def artifacts_ready() -> dict:
    """Which modules' build outputs exist (used by run.py, the backend and tests)."""
    return {
        "data": TICKETS_JSON.exists() and (SPLITS / "test.json").exists(),
        "classification": MODELS_PKL.exists(),
        "retrieval": INDEX_PKL.exists() and EMBEDDINGS_NPY.exists(),
        "rag": CONFIDENCE_JSON.exists(),
    }


def llm_keys_present() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY"))


ARTIFACTS.mkdir(parents=True, exist_ok=True)
