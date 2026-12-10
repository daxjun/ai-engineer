"""Optional GenAI layer: rewrites the top resolution path into a short analyst-ready note.

Grounding guard: the model only sees retrieved evidence, must cite source ids, and its output is rejected
(falls back to the deterministic summary) if it cites any id that is not in the evidence.
Disabled unless ANTHROPIC_API_KEY or OPENAI_API_KEY is set.
"""
import json
import os
import re

import httpx

from . import config as C

PROMPT = """You are an IT service desk assistant. Using ONLY the evidence below, write a concise resolution note
(max 5 numbered steps) for the analyst. Cite the source id in square brackets after each step, e.g. [TKT100123] or
[KB-1001]. If the evidence does not support a fix, reply exactly: INSUFFICIENT_EVIDENCE.

Ticket: {ticket}

Evidence:
{evidence}
"""


def summarise(ticket: dict, path: dict):
    if not C.LLM_ENABLED or not path:
        return None
    ev = "\n".join(f"[{e['source_id']}] ({e['source_type']}) {e['excerpt']}" for e in path["evidence"])
    prompt = PROMPT.format(ticket=f"{ticket.get('title')} - {ticket.get('description')}", evidence=ev)
    try:
        if os.getenv("ANTHROPIC_API_KEY") and C.LLM_PROVIDER == "anthropic":
            r = httpx.post("https://api.anthropic.com/v1/messages", timeout=20, headers={
                "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                "content-type": "application/json"},
                json={"model": C.LLM_MODEL or "claude-sonnet-4-5", "max_tokens": 400,
                      "messages": [{"role": "user", "content": prompt}]})
            text = r.json()["content"][0]["text"]
        elif os.getenv("OPENAI_API_KEY"):
            r = httpx.post("https://api.openai.com/v1/chat/completions", timeout=20, headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                json={"model": C.LLM_MODEL or "gpt-4o-mini", "messages": [{"role": "user", "content": prompt}]})
            text = r.json()["choices"][0]["message"]["content"]
        else:
            return None
    except Exception as e:  # network / auth errors never break the main flow
        return {"text": None, "status": f"llm_error: {type(e).__name__}"}
    if "INSUFFICIENT_EVIDENCE" in text:
        return {"text": None, "status": "llm_declined_insufficient_evidence"}
    allowed = {e["source_id"] for e in path["evidence"]}
    cited = set(re.findall(r"\[([A-Z]+-?\d+)\]", text))
    if not cited or not cited <= allowed:
        return {"text": None, "status": "rejected_ungrounded_citations", "cited": sorted(cited)}
    return {"text": text.strip(), "status": "grounded", "cited": sorted(cited)}
