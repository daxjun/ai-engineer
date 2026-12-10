"""Orchestrates the end-to-end analysis pipeline."""
import csv
import json
import time

from . import config as C
from .classifier import TicketClassifier
from .confidence import assess
from .llm import summarise
from .recommender import Recommender
from .redact import found_pii, redact
from .retriever import Retriever
from .store import Store, now
from .text import ticket_text, informative_tokens


def load_tickets(path=C.TICKETS_CSV):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:  # redact once at ingestion: nothing downstream (index, UI, export) sees raw PII
        r["description"] = redact(r["description"])
        r["title"] = redact(r["title"])
    return rows


class Engine:
    def __init__(self, tickets=None, store: Store = None, use_feedback=True):
        self.taxonomy = json.loads(C.TAXONOMY_JSON.read_text())
        self.kb = json.loads(C.KB_JSON.read_text())
        self.tickets = tickets if tickets is not None else load_tickets()
        self.classifier = TicketClassifier(self.taxonomy).fit(self.tickets)
        self.retriever = Retriever(self.tickets, self.kb)
        self.recommender = Recommender(self.tickets, self.kb)
        self.store = store
        self.use_feedback = use_feedback

    def analyze(self, ticket: dict, role: str = "L1_analyst", filters: dict = None, persist=True, k=C.TOP_K,
                mode="hybrid", use_llm=True, exclude_ids=()):
        t0 = time.perf_counter()
        pii = found_pii(f"{ticket.get('title', '')} {ticket.get('description', '')}")
        clean = {**ticket, "title": redact(ticket.get("title", "")), "description": redact(ticket.get("description", ""))}
        clean.setdefault("created_at", now())
        if not clean.get("created_at"):
            clean["created_at"] = now()

        cls = self.classifier.predict(clean)
        fw = self.store.feedback_weights() if (self.store and self.use_feedback) else {}
        matches, hidden = self.retriever.search_tickets(clean, cls, role=role, filters=filters, k=k, mode=mode,
                                                        feedback_weights=fw, exclude_ids=exclude_ids)
        for m in matches:
            m["feedback_weight"] = fw.get(m["ticket_id"], 1.0)
        kb_all = self.retriever.search_kb(clean, cls, k=len(self.kb))
        kb_hits = kb_all[:3]
        recs = self.recommender.recommend(matches, kb_hits, kb_hits_all=kb_all)
        n_inf = len(informative_tokens(ticket_text(clean), self.retriever.tix.vocab))
        conf = assess(cls, matches, recs, n_inf, kb_hits)

        if conf["level"] == "LOW":
            for p in recs["paths"]:
                p["withheld"] = True  # shown only as reference, never as the answer
        llm = summarise(clean, recs["paths"][0]) if (use_llm and recs["paths"] and conf["level"] != "LOW") else None

        result = {
            "input": clean, "pii_redacted": pii, "classification": cls, "similar_tickets": matches,
            "duplicates": [m["ticket_id"] for m in matches if m["match_type"] == "DUPLICATE"],
            "hidden_restricted_matches": hidden, "kb_articles": kb_hits, "recommendation": recs,
            "confidence": conf, "llm_summary": llm,
        }
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if persist and self.store:
            result["analysis_id"] = self.store.save_analysis(clean, role, cls, matches, recs, conf, result["latency_ms"])
        return result

    def search(self, query: str, role="L1_analyst", filters=None, k=25):
        t = {"title": query, "description": "", "service": (filters or {}).get("application", "")}
        if not query.strip():  # pure filter browse
            rows = [r for r in self.tickets if self.retriever._passes(r, filters or {})
                    and (r.get("confidential") != "yes" or role in C.PRIVILEGED_ROLES)]
            rows = sorted(rows, key=lambda r: r["created_at"], reverse=True)[:k]
            return [{**{f: r[f] for f in ("ticket_id", "title", "service", "environment", "category", "subcategory",
                                          "priority", "status", "assignment_group", "created_at", "resolution")},
                     "excerpt": r["description"][:200], "score": None, "match_type": "", "reasons": []} for r in rows], 0
        return self.retriever.search_tickets(t, None, role=role, filters=filters, k=k, mode="hybrid")

    def baseline_mttr(self):
        hrs = [float(t["resolution_hours"]) for t in self.tickets if t.get("resolution_hours")]
        by_cat = {}
        for t in self.tickets:
            if t.get("resolution_hours"):
                by_cat.setdefault(t["category"], []).append(float(t["resolution_hours"]))
        return {"overall_hours": round(sum(hrs) / len(hrs), 2), "n": len(hrs),
                "by_category": {k: round(sum(v) / len(v), 2) for k, v in sorted(by_cat.items())}}
