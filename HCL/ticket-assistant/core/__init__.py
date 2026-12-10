"""Shared contract used by every module. Changes here are team decisions.

    config.py      paths, model names, default thresholds, which artifacts each module writes
    schemas.py     the JSON contract: dataset Ticket, API request/response, LLM output
    interfaces.py  what each module passes to the next, plus checkers
    redact.py      PII redaction (runs before indexing, storage and any LLM call)
    text.py        shared text helpers (sentence splitter, error codes, scope/environment cues)
    llm.py         LiteLLM wrapper with cache and provider fallback
    fixtures/      sample inputs/outputs so each module can be developed alone
"""
