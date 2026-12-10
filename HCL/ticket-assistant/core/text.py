"""Small text helpers shared by several modules. Owner: integration (shared contract).

Retrieval uses the error-code extractor for match reasons and reranker features;
the RAG confidence gate uses it, and the scope/environment detectors, to decide
what to ask the user for. Change behaviour here only with the team.
"""
from __future__ import annotations

import re

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    """Sentence splitter that does not break on IPs, versions or error codes."""
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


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
_ENV = re.compile(r"\b(prod|production|uat|dev|staging|test env)\b", re.I)
_SCOPE = re.compile(r"\b(everyone|all users|whole|team|users|customers|only me|just me|just my|only my|"
                    r"people|department|office|floor|nobody|colleagues)\b", re.I)


def extract_error_codes(text: str) -> set[str]:
    out = set()
    for p in _ERROR_PATTERNS:
        for m in p.findall(text):
            out.add(re.sub(r"\s+", "", m.lower()))
    return out


def mentions_environment(text: str) -> bool:
    return bool(_ENV.search(text))


def mentions_scope(text: str) -> bool:
    return bool(_SCOPE.search(text))
