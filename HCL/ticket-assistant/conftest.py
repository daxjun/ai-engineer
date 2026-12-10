"""Shared pytest setup for every module's tests (core/, classification/, retrieval/, rag/, backend/, tests/)."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Keep tests away from the real audit DB and LLM cache, and never call a real LLM.
_tmp = tempfile.mkdtemp(prefix="ticket-assistant-tests-")
os.environ["APP_DB"] = os.path.join(_tmp, "test.db")
os.environ["LLM_DISABLED"] = "0"
os.environ.pop("GROQ_API_KEY", None)
os.environ.pop("GEMINI_API_KEY", None)

import pytest  # noqa: E402

from core import config, llm  # noqa: E402

config.LLM_CACHE_JSON = Path(_tmp) / "llm_cache.json"


@pytest.fixture
def fake_llm():
    """Install a fake LLM transport; yields a list to which tests append canned replies."""
    replies: list = []
    calls: list = []

    def transport(model, messages, json_mode):
        calls.append({"model": model, "messages": messages, "json_mode": json_mode})
        r = replies.pop(0) if replies else ""
        if isinstance(r, Exception):
            raise r
        return r

    llm._TRANSPORT = transport
    llm._cache = {}
    yield replies, calls
    llm._TRANSPORT = None
    llm._cache = {}


def needs(*modules: str):
    """Skip marker for tests that need other modules' build outputs, e.g. needs("classification", "retrieval")."""
    ready = config.artifacts_ready()
    missing = [m for m in modules if not ready[m]]
    return pytest.mark.skipif(bool(missing), reason=f"not built yet: {', '.join(missing)} (python run.py)")
