"""Parse raw text tickets, add summaries, validate, write data/tickets.json.

Owner: backend member (data pipeline).

Steps
  1. parse each "=== TICKET ===" block (X-Gen-Id, Subject, body)
  2. join the sidecar labels from data/raw/labels.json by X-Gen-Id
  3. write short_summary / long_summary with --summaries:
       auto     (default) reference summaries from the generator where they exist,
                otherwise the LLM (same prompt as the live summarizer), otherwise extractive
       facts    generator reference summaries only
       llm      always the LLM, 10 tickets per call, extractive fallback per ticket
       extractive
  4. validate every record against the Pydantic Ticket model; retry a failed record once
     with extractive summaries, then log it to data/rejects.json

Organiser-supplied data goes through the same step: write it in the raw text format with
its own labels.json and run this script.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from core import config  # noqa: E402
from rag import summarizer  # noqa: E402
from core.schemas import Ticket  # noqa: E402

LABEL_FIELDS = [
    "ticket_id", "category", "subcategory", "impact", "urgency", "priority", "sla_hours",
    "affected_service", "application", "environment", "assignment_group", "status",
    "resolution_notes", "kb_id", "duplicate_group_id", "restricted", "created_at", "resolved_at",
]


def parse_raw(text: str) -> list[dict]:
    out = []
    for block in text.split("=== TICKET ==="):
        block = block.strip("\n")
        if not block.strip():
            continue
        m = re.match(r"X-Gen-Id:\s*(\S+)\nSubject:\s*(.*?)\n(.*)", block, re.S)
        if not m:
            out.append({"gen_id": None, "error": "unparseable block", "raw": block[:200]})
            continue
        out.append({"gen_id": m.group(1), "title": m.group(2).strip(), "description": m.group(3).strip()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", choices=["auto", "facts", "llm", "extractive"], default="auto")
    args = ap.parse_args()

    parsed = parse_raw(config.RAW_TEXT.read_text(encoding="utf-8"))
    labels = {l["gen_id"]: l for l in json.loads(config.LABELS_JSON.read_text(encoding="utf-8"))}
    rejects, rows = [], []

    # Decide the summary source per ticket.
    need_llm = []
    for p in parsed:
        if p.get("error"):
            rejects.append({"gen_id": None, "reason": p["error"], "raw": p.get("raw")})
            continue
        lab = labels.get(p["gen_id"])
        if lab is None:
            rejects.append({"gen_id": p["gen_id"], "reason": "no sidecar label"})
            continue
        ref = lab.get("reference_summary")
        mode = args.summaries
        if mode in ("auto", "facts") and ref:
            p["summary"], p["summary_source"] = ref, "generator_facts"
        elif mode == "extractive" or (mode == "facts" and not ref):
            s = summarizer.extractive(p["title"], p["description"])
            p["summary"], p["summary_source"] = {"short": s.short, "long": s.long}, "extractive"
        else:
            need_llm.append(p)
        p["label"] = lab
        rows.append(p)

    for i in range(0, len(need_llm), 10):  # batch 10 tickets per LLM call
        batch = need_llm[i:i + 10]
        sums = summarizer.summarize_batch(
            [{"id": p["gen_id"], "title": p["title"], "description": p["description"]} for p in batch])
        for p, s in zip(batch, sums):
            p["summary"] = {"short": s.short, "long": s.long}
            p["summary_source"] = s.generator

    tickets = []
    for p in rows:
        lab = p["label"]
        rec = {k: lab[k] for k in LABEL_FIELDS}
        rec.update(title=p["title"], description=p["description"],
                   short_summary=p["summary"]["short"], long_summary=p["summary"]["long"],
                   is_synthetic=True)
        for attempt in range(2):
            try:
                t = Ticket.model_validate(rec)
                tickets.append(json.loads(t.model_dump_json()))
                break
            except ValidationError as e:
                if attempt == 0:  # retry once with extractive summaries
                    s = summarizer.extractive(p["title"], p["description"])
                    rec.update(short_summary=s.short, long_summary=s.long)
                    p["summary_source"] = "extractive_retry"
                else:
                    rejects.append({"gen_id": p["gen_id"], "ticket_id": rec.get("ticket_id"),
                                    "reason": str(e).splitlines()[0:3]})

    tickets.sort(key=lambda t: t["ticket_id"])
    config.TICKETS_JSON.write_text(json.dumps(tickets, indent=1), encoding="utf-8", newline="\n")
    config.REJECTS_JSON.write_text(json.dumps(rejects, indent=1), encoding="utf-8", newline="\n")
    src = Counter(p.get("summary_source") for p in rows)
    print(f"wrote {len(tickets)} valid tickets -> data/tickets.json; {len(rejects)} rejects -> data/rejects.json")
    print(f"  summary sources: {dict(src)}")


if __name__ == "__main__":
    main()
