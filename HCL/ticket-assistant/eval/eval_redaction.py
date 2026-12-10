"""PII redaction recall on the ~20% of tickets that carry planted fake PII. Owner: RAG member.

The generator records every PII value it planted (labels.json), so recall is
exact. Names in sign-offs are deliberately not covered by the regex: that gap
is reported, not hidden.
"""
from __future__ import annotations

import json
import re

from core import config
from core.redact import redact
from eval.common import labels, write_json


def main() -> None:
    lab = labels()
    tickets = json.loads(config.TICKETS_JSON.read_text(encoding="utf-8"))
    by_type: dict = {}
    fp_tickets = 0
    names_left = 0
    with_names = 0
    names = set(json.loads(json.dumps(__import__("yaml").safe_load(config.TEMPLATES_YAML.read_text(encoding="utf-8"))["pools"]["names"])))
    for t in tickets:
        l = lab[t["ticket_id"]]
        r = redact(f"{t['title']}\n{t['description']}")
        got = [v.lower() for _, v in r.spans]
        for p in l["pii"]:
            d = by_type.setdefault(p["type"], {"planted": 0, "found": 0})
            d["planted"] += 1
            if any(p["value"].lower() in g or g in p["value"].lower() for g in got):
                d["found"] += 1
        if not l["pii"] and r.spans:
            fp_tickets += 1
        signed = [n for n in names if re.search(rf"\b{n}\b", t["description"])]
        if signed:
            with_names += 1
            names_left += 1  # regex scope excludes free-form names by design
    total = sum(d["planted"] for d in by_type.values())
    found = sum(d["found"] for d in by_type.values())
    out = {"planted": total, "found": found, "recall": round(found / max(1, total), 4), "by_type": by_type,
           "tickets_without_pii_but_redacted": fp_tickets,
           "tickets_with_free_form_names_left_unredacted": names_left,
           "note": "Free-form personal names (e.g. sign-offs) are outside the regex scope and remain in the text."}
    write_json("redaction.json", out)
    print(f"PII recall {found}/{total} = {out['recall']:.3f}; false-positive tickets {fp_tickets}; "
          f"{with_names} tickets still contain a first name")


if __name__ == "__main__":
    main()
