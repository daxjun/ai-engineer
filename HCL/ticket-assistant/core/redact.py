"""PII redaction and restricted-field masking. Shared (core/): every module redacts before indexing, storing or calling an LLM.

Runs before indexing and before any LLM call. Regex covers emails, IPv4
addresses, phone numbers and employee IDs. Known gap (reported): free-form
personal names are not detected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_EMP = re.compile(
    r"\bEMP-?\d{4,8}\b|(?<=\bemployee id[:\s])\s*\d{5,8}\b|(?<=\bemp id[:\s])\s*\d{5,8}\b",
    re.I,
)
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\.?\d)")
# Candidate phone spans; accepted only if they hold 10-13 digits, so error codes,
# event IDs, dates and counts are left alone.
_PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[\s-]?)?(?:\(\d{2,5}\)[\s-]?)?\d[\d\s-]{6,}\d(?!\w|\.\d)")

PLACEHOLDER = {"email": "[EMAIL]", "employee_id": "[EMPLOYEE_ID]", "ipv4": "[IP]", "phone": "[PHONE]"}


@dataclass
class Redaction:
    text: str
    types: list[str] = field(default_factory=list)  # unique types, first-seen order
    counts: dict = field(default_factory=dict)
    spans: list[tuple[str, str]] = field(default_factory=list)  # (type, original) for evaluation only


def redact(text: str) -> Redaction:
    if not text:
        return Redaction(text or "")
    found: list[tuple[str, str]] = []

    def sub(kind: str, pattern: re.Pattern, s: str, check=None) -> str:
        def repl(m: re.Match) -> str:
            val = m.group(0)
            if check and not check(val):
                return val
            found.append((kind, val.strip()))
            lead = val[: len(val) - len(val.lstrip())]
            return lead + PLACEHOLDER[kind]
        return pattern.sub(repl, s)

    out = sub("email", _EMAIL, text)
    out = sub("employee_id", _EMP, out)
    out = sub("ipv4", _IPV4, out)
    out = sub("phone", _PHONE, out, check=lambda v: 10 <= sum(c.isdigit() for c in v) <= 13)
    types: list[str] = []
    counts: dict = {}
    for kind, _ in found:
        counts[kind] = counts.get(kind, 0) + 1
        if kind not in types:
            types.append(kind)
    return Redaction(out, types, counts, found)


def mask_restricted(item: dict, role: str) -> dict:
    """Restricted tickets show only their title as evidence to non-privileged roles."""
    if not item.get("restricted") or role == "privileged":
        return item
    masked = dict(item)
    note = "[restricted - title only]"
    for k in ("excerpt", "resolution_notes", "short_summary", "long_summary", "description"):
        if k in masked:
            masked[k] = note
    return masked
