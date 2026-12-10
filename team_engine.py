"""Bridge from the analyst API to the team's offline serving pipeline."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "team-model"))
os.environ.setdefault("DENSE_BACKEND", "lsa")
os.environ.setdefault("RERANK_BACKEND", "features")
os.environ.setdefault("LLM_DISABLED", "1")

from app import config
from app.pipeline import Resources, analyze
from app.redact import redact, mask_restricted
from app.schemas import TicketIn


@lru_cache(maxsize=1)
def resources():
    return Resources.load()


def history():
    rows = []
    for split in ("train", "val"):
        for raw in json.loads((config.SPLITS / f"{split}.json").read_text(encoding="utf-8")):
            r = mask_restricted(raw, "analyst")
            if r["status"].lower() not in {"closed", "resolved"} or not r["resolved_at"]:
                continue
            rows.append({**{k:r[k] for k in ("category","environment","status","created_at","resolved_at")},
                         "id":r["ticket_id"],"service":r["affected_service"],"title":redact(r["title"]).text,
                         "description":redact(r["description"]).text,"resolution":redact(r["resolution_notes"]).text})
    return rows


def run(service, title, description, created):
    ticket = TicketIn(title=title, description=description or title, affected_service=service, created_at=created)
    model, _ = analyze(ticket, resources())
    rec = model.recommendation
    steps = [s.model_dump() for s in rec.steps]
    usable = bool(steps) and rec.overall_confidence.lower() != "low"
    return {"action":"recommend" if usable else "clarify",
            "classification":{k:getattr(model.classification,k).label for k in ("category","subcategory","priority")},
            "confidence":rec.overall_confidence,"steps":steps if usable else [],
            "resolution":" ".join(s["text"] for s in steps) if usable else "",
            "source":", ".join(dict.fromkeys(s["source_id"] for s in steps)) if usable else "",
            "question":rec.fallback.message if rec.fallback else "Verify the symptoms and affected scope with the analyst.",
            "model_versions":model.model_versions,"banner":rec.banner,
            "matches":[m.model_dump() for m in model.similar_tickets]}


if __name__ == "__main__":
    from app.classifier import main as train
    from app.retriever import main as index
    train()
    index()
