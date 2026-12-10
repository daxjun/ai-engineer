"""PII / secret redaction applied before indexing, display and export."""
import re

PATTERNS = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("SECRET", re.compile(r"(?i)\b(password|pwd|passcode|pin)\s*(is|:|=)\s*\S+")),
    ("PHONE", re.compile(r"\+?\d[\d\s-]{8,}\d")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("EMP_ID", re.compile(r"\bEMP\d{4,}\b")),
]


def redact(text: str) -> str:
    if not text:
        return text
    out = text
    for label, pat in PATTERNS:
        if label == "SECRET":
            out = pat.sub(lambda m: f"{m.group(1)} {m.group(2)} [REDACTED_SECRET]", out)
        else:
            out = pat.sub(f"[{label}]", out)
    return out


def found_pii(text: str) -> list:
    return [label for label, pat in PATTERNS if text and pat.search(text)]
