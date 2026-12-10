"""Shared text helpers."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .redact import redact

TOKEN = re.compile(r"[a-z0-9][a-z0-9_.\-]*[a-z0-9]|[a-z0-9]")
EXTRA_STOP = {"please", "help", "hi", "hello", "thanks", "team", "issue", "problem", "asap", "today", "yesterday",
              "morning", "working", "work", "need", "fix", "user", "users", "redacted_secret", "email", "phone", "ip",
              "emp_id"}
STOP = set(ENGLISH_STOP_WORDS) | EXTRA_STOP


def ticket_text(t: dict, with_meta: bool = False) -> str:
    txt = f"{t.get('title', '')}. {t.get('description', '')}"
    txt = redact(txt)
    if with_meta:
        svc = (t.get("service") or "").replace(" ", "_").lower()
        env = (t.get("environment") or "").lower()
        if svc:
            txt += f" svc_{svc} {t.get('service', '')}"
        if env:
            txt += f" env_{env}"
    return txt


def tokens(text: str) -> list:
    return [w for w in TOKEN.findall((text or "").lower()) if w not in STOP and len(w) > 1]


def informative_tokens(text: str, vocab: set) -> list:
    """tokens of the input that the system actually knows about (exist in the historical vocabulary)"""
    return [w for w in tokens(text) if w in vocab]
