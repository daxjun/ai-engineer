"""Short and long ticket summaries. Owner: RAG member.

The same prompt is used by data/to_json.py (dataset conversion) and by the API
for live tickets, so the dataset's reference summaries double as an evaluation
target. If the LLM fails, the fallback is extractive: the cleaned title for the
short summary and the description's first two sentences for the long one.
"""
from __future__ import annotations

import re

from core import llm
from core.redact import redact
from core.schemas import LLMSummaryBatch, Summary, split_sentences

SUMMARY_SYSTEM = (
    "You summarise IT support tickets for service desk analysts. Use only facts stated in the "
    "ticket. Never guess a root cause, an error code, an environment or a number of users."
)

SUMMARY_INSTRUCTIONS = """For each ticket write:
- short_summary: one sentence of at most 20 words naming the symptom and the affected system.
- long_summary: 3 to 5 sentences covering the symptom, any error codes, the scope of impact,
  the environment and what the user already tried. If scope or environment is not stated, say so.
Return JSON: {"items": [{"id": "<id>", "short_summary": "...", "long_summary": "..."}]}
in the same order as the tickets."""


def build_prompt(items: list[dict]) -> str:
    blocks = [f"### id: {it['id']}\nTitle: {it['title']}\nDescription:\n{it['description']}" for it in items]
    return SUMMARY_INSTRUCTIONS + "\n\nTickets:\n\n" + "\n\n".join(blocks)


_GREETING = re.compile(r"^(hi|hello|hey|dear|good (morning|afternoon|evening))\b[^.\n]{0,25}[,!]?\s*$", re.I)
_SIGNOFF = re.compile(r"^(thanks|thank you|thx|regards|best|cheers|kind regards)\b", re.I)


_INLINE_GREETING = re.compile(r"^(hi|hello|hey|dear|good (morning|afternoon|evening))\b(\s+(team|all|there|it|"
                              r"support|it team))?\s*[,!:-]\s*", re.I)


def clean_description(description: str) -> str:
    lines = [ln.strip() for ln in description.strip().splitlines() if ln.strip()]
    if lines and _GREETING.match(lines[0]):
        lines = lines[1:]
    if lines:
        lines[0] = _INLINE_GREETING.sub("", lines[0])
    out = []
    for ln in lines:
        if _SIGNOFF.match(ln):
            break
        out.append(ln)
    return " ".join(out) if out else description.strip()


def _sentence(s: str) -> str:
    s = s.strip()
    s = s[:1].upper() + s[1:]
    return s if s.endswith((".", "!", "?")) else s + "."


def extractive(title: str, description: str) -> Summary:
    words = title.strip().split()
    short = _sentence(" ".join(words[:20])) if words else "No title given."
    sents = split_sentences(clean_description(description))
    long_sents = [_sentence(s) for s in sents[:2]]
    if len(long_sents) < 2:
        long_sents.append(_sentence(f"Reported subject: {title.strip()}"))
    return Summary(short=short, long=" ".join(long_sents), generator="extractive")


def _valid(short: str, long: str) -> bool:
    return bool(short.strip()) and len(short.split()) <= 20 and 2 <= len(split_sentences(long)) <= 6


def summarize_batch(items: list[dict], already_redacted: bool = False) -> list[Summary]:
    """items: [{id, title, description}] -> one Summary per item (LLM or extractive)."""
    clean = []
    for it in items:
        if already_redacted:
            clean.append(it)
        else:
            clean.append({"id": it["id"], "title": redact(it["title"]).text,
                          "description": redact(it["description"]).text})
    out: list[Summary] = [extractive(it["title"], it["description"]) for it in clean]
    if not llm.available():
        return out
    obj, _meta = llm.complete_json(build_prompt(clean), LLMSummaryBatch, system=SUMMARY_SYSTEM,
                                   purpose="summary")
    if obj is None:
        return out
    by_id = {str(x.get("id")): x for x in obj.items if isinstance(x, dict)}
    for i, it in enumerate(clean):
        x = by_id.get(str(it["id"]))
        if x and _valid(str(x.get("short_summary", "")), str(x.get("long_summary", ""))):
            out[i] = Summary(short=x["short_summary"].strip(), long=x["long_summary"].strip(), generator="llm")
    return out


def summarize(title: str, description: str, already_redacted: bool = False) -> Summary:
    return summarize_batch([{"id": "1", "title": title, "description": description}], already_redacted)[0]
