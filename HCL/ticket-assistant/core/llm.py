"""LiteLLM wrapper with a disk cache and a provider fallback. Owner: RAG member (shared in core/ because data generation uses it too).

Rules from the design:
  * temperature 0, JSON output mode for structured calls
  * every call cached in artifacts/llm_cache.json, keyed by a hash of the prompt
  * output validated against a Pydantic model; on failure retry once,
    then try the backup provider, then return None so the caller uses its
    non-LLM fallback

Nothing here raises to the caller. If no API key is set (or LLM_DISABLED=1)
`available()` is False and every call returns None immediately, which keeps
the demo working without Wi-Fi.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from typing import Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from core import config

T = TypeVar("T", bound=BaseModel)

_lock = threading.Lock()
_cache: Optional[dict] = None
STATS = {"calls": 0, "cache_hits": 0, "failures": 0, "validation_failures": 0, "last_error": None,
         "last_model": None}

# Tests replace this with a fake: (model, messages, json_mode) -> str
_TRANSPORT = None


def available() -> bool:
    if config.LLM_DISABLED or os.getenv("LLM_DISABLED", "0") == "1":
        return False
    if _TRANSPORT is not None:
        return True
    if not config.llm_keys_present():
        return False
    try:
        import litellm  # noqa: F401
    except Exception:
        return False
    return True


def models() -> list[str]:
    out = []
    if os.getenv("GROQ_API_KEY") or _TRANSPORT is not None:
        out.append(config.LLM_MODEL)
    if os.getenv("GEMINI_API_KEY") or _TRANSPORT is not None:
        out.append(config.LLM_BACKUP_MODEL)
    return out or [config.LLM_MODEL]


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(config.LLM_CACHE_JSON.read_text(encoding="utf-8")) if config.LLM_CACHE_JSON.exists() else {}
        except Exception:
            _cache = {}
    return _cache


def _save_cache() -> None:
    tmp = config.LLM_CACHE_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(_cache), encoding="utf-8", newline="\n")
    # os.replace is atomic on Windows and POSIX, but Windows can briefly lock the target
    # (antivirus, indexer). Retry a few times; the cache is best-effort.
    for attempt in range(5):
        try:
            tmp.replace(config.LLM_CACHE_JSON)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))


def _key(model: str, messages: list[dict], json_mode: bool) -> str:
    raw = json.dumps({"m": model, "msgs": messages, "j": json_mode}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _call(model: str, messages: list[dict], json_mode: bool) -> str:
    if _TRANSPORT is not None:
        return _TRANSPORT(model, messages, json_mode)
    import litellm

    kwargs = dict(model=model, messages=messages, temperature=0, timeout=config.LLM_TIMEOUT_S)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = litellm.completion(**kwargs)
    return resp.choices[0].message.content or ""


def _messages(prompt: str, system: Optional[str]) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _cached_call(model: str, msgs: list[dict], json_mode: bool, attempt: int) -> Optional[str]:
    key = _key(model, msgs, json_mode) + (f":{attempt}" if attempt else "")
    with _lock:
        cache = _load_cache()
        if key in cache:
            STATS["cache_hits"] += 1
            return cache[key]
    try:
        STATS["calls"] += 1
        text = _call(model, msgs, json_mode)
    except Exception as e:  # network, rate limit, auth: all mean "use the fallback"
        STATS["failures"] += 1
        STATS["last_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        return None
    return text


def _store(model: str, msgs: list[dict], json_mode: bool, attempt: int, text: str) -> None:
    key = _key(model, msgs, json_mode) + (f":{attempt}" if attempt else "")
    with _lock:
        _load_cache()[key] = text
        _save_cache()


def complete_text(prompt: str, system: Optional[str] = None, purpose: str = "") -> Optional[str]:
    if not available():
        return None
    msgs = _messages(prompt, system)
    for model in models():
        text = _cached_call(model, msgs, False, 0)
        if text and text.strip():
            _store(model, msgs, False, 0, text)
            STATS["last_model"] = model
            return text
    return None


def parse_json(text: str) -> Optional[dict]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def complete_json(prompt: str, schema: Type[T], system: Optional[str] = None,
                  purpose: str = "") -> tuple[Optional[T], dict]:
    """Returns (validated model or None, meta). meta says which model answered."""
    meta = {"model": None, "attempts": 0, "cached": False, "error": None}
    if not available():
        meta["error"] = "llm unavailable"
        return None, meta
    msgs = _messages(prompt, system)
    t0 = time.time()
    for model in models():
        for attempt in range(2):  # retry once per provider
            meta["attempts"] += 1
            hits_before = STATS["cache_hits"]
            text = _cached_call(model, msgs, True, attempt)
            if text is None:
                break  # provider failed (network / quota); try the backup provider
            data = parse_json(text)
            try:
                if data is None:
                    raise ValueError("not JSON")
                obj = schema.model_validate(data)
            except (ValidationError, ValueError) as e:
                STATS["validation_failures"] += 1
                meta["error"] = f"validation: {str(e)[:200]}"
                continue
            _store(model, msgs, True, attempt, text)  # only valid outputs are cached
            meta.update(model=model, cached=STATS["cache_hits"] > hits_before,
                        latency_ms=int((time.time() - t0) * 1000))
            STATS["last_model"] = model
            return obj, meta
    return None, meta
