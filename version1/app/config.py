"""Central configuration. Thresholds are tuned on the synthetic data (see reports/EVALUATION.md)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "assistant.db"))
REPORTS_DIR = ROOT / "reports"

TICKETS_CSV = DATA_DIR / "tickets.csv"
KB_JSON = DATA_DIR / "kb_articles.json"
TAXONOMY_JSON = DATA_DIR / "taxonomy.json"

# --- retrieval ---
TOP_K = 10
W_SEMANTIC = 0.45      # LSA (latent semantic) cosine
W_LEXICAL = 0.35       # TF-IDF cosine (keyword overlap)
W_META = 0.20          # metadata agreement (service / environment / category)
W_BM25_RERANK = 0.30   # BM25 (relative) used only to re-order candidates - tuned in scripts/tune_weights.py
LSA_DIM = 160

# match labels on the hybrid score
DUPLICATE_SCORE = 0.62          # + same service + within DUPLICATE_WINDOW_H => DUPLICATE (likely same live incident)
DUPLICATE_WINDOW_H = 48
STRONG_DUPLICATE_SCORE = 0.80   # near-identical text regardless of time
RELATED_SCORE = 0.40
MIN_EVIDENCE_SCORE = 0.30       # below this a historical ticket is not used as evidence

# --- confidence gate ---
HIGH_CONF = 0.70
MEDIUM_CONF = 0.50
MIN_INFORMATIVE_TOKENS = 4

# --- access control (demo RBAC) ---
# roles allowed to see tickets flagged confidential (HR / Payroll)
PRIVILEGED_ROLES = {"L2_analyst", "admin"}
ROLES = ["L1_analyst", "L2_analyst", "admin"]

# --- optional LLM summariser (off unless a key is present) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")  # anthropic | openai
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_ENABLED = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")) and os.getenv("LLM_DISABLED") != "1"
