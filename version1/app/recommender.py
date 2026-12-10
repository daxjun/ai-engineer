"""FR-03 / FR-04 Evidence-backed resolution recommendation.

Resolved, well-documented similar tickets are grouped by *what fixed them* (resolution-text similarity).
Each group becomes a candidate resolution path, weighted by the similarity of its supporting tickets and
analyst feedback. Approved KB articles are linked to the path they agree with, or offered as their own path.
Every path carries its evidence: source id, excerpt and the reason it supports the recommendation.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config as C

LOW_QUALITY = re.compile(r"^(fixed|resolved|done.*|closed|issue resolved by itself)\.?$", re.I)


def is_useful_note(note: str) -> bool:
    return bool(note) and len(note) >= 40 and not LOW_QUALITY.match(note.strip())


class Recommender:
    def __init__(self, tickets, kb):
        notes = [t["resolution"] for t in tickets if is_useful_note(t.get("resolution", ""))]
        kb_txt = [" ".join(a["resolution_steps"]) for a in kb]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(notes + kb_txt)
        self.kb = kb
        self.kb_mat = self.vec.transform(kb_txt)

    def recommend(self, matches, kb_hits, max_paths=3, kb_hits_all=None):
        kb_hits_all = kb_hits_all or kb_hits
        evidence = [m for m in matches if m["score"] >= C.MIN_EVIDENCE_SCORE and m["status"] in ("Resolved", "Closed")]
        skipped_low_quality = [m["ticket_id"] for m in evidence if not is_useful_note(m["resolution"])]
        evidence = [m for m in evidence if is_useful_note(m["resolution"])]

        clusters = []  # each: {rep_vec, items: [...], weight}
        if evidence:
            V = self.vec.transform([m["resolution"] for m in evidence])
            for j, m in enumerate(evidence):
                placed = False
                for c in clusters:
                    if cosine_similarity(V[j], c["rep"])[0, 0] >= 0.35:
                        c["items"].append(m)
                        c["weight"] += m["score"] * m.get("feedback_weight", 1.0)
                        placed = True
                        break
                if not placed:
                    clusters.append({"rep": V[j], "items": [m], "weight": m["score"] * m.get("feedback_weight", 1.0)})

        # link each cluster to the approved KB article it agrees with:
        # "same fix" (resolution-text similarity) + "same symptoms" (KB retrieval score), within the cluster's subcategory
        kb_q = {a["kb_id"]: a["score"] for a in kb_hits_all}
        for c in clusters:
            kb_sim = cosine_similarity(c["rep"], self.kb_mat).ravel()
            subs = [m["subcategory"] for m in c["items"]]
            maj_sub = max(set(subs), key=subs.count)
            combo = np.array([(0.6 * kb_sim[i] + 0.4 * kb_q.get(a["kb_id"], 0)) * (1.0 if a["subcategory"] == maj_sub else 0.3)
                              for i, a in enumerate(self.kb)])
            kb_i = int(np.argmax(combo))
            ok = kb_sim[kb_i] >= 0.2 or (self.kb[kb_i]["subcategory"] == maj_sub and kb_q.get(self.kb[kb_i]["kb_id"], 0) >= 0.35)
            c["kb"] = self.kb[kb_i] if ok else None
            c["kb_sim"] = float(combo[kb_i])
        # clusters that point to the same approved fix are the same resolution path, written differently
        merged = {}
        for c in clusters:
            key = c["kb"]["kb_id"] if c["kb"] else id(c)
            if key in merged:
                merged[key]["items"] += c["items"]
                merged[key]["weight"] += c["weight"]
            else:
                merged[key] = c
        clusters = list(merged.values())
        for c in clusters:
            c["items"].sort(key=lambda m: -m["score"])

        total = sum(c["weight"] for c in clusters) or 1.0
        clusters.sort(key=lambda c: -c["weight"])
        paths = []
        used_kb = set()
        for c in clusters[:max_paths]:
            lead = c["items"][0]
            kb_link = c["kb"]
            ev = []
            for m in c["items"][:5]:
                ev.append({
                    "source_type": "ticket", "source_id": m["ticket_id"], "title": m["title"],
                    "excerpt": m["resolution"][:240], "symptom_excerpt": m["excerpt"][:160],
                    "similarity": m["score"], "match_type": m["match_type"],
                    "reason": "; ".join(m["reasons"][:3]) or "similar historical ticket",
                })
            if kb_link:
                used_kb.add(kb_link["kb_id"])
                ev.append({
                    "source_type": "kb", "source_id": kb_link["kb_id"], "title": kb_link["title"],
                    "excerpt": " ".join(kb_link["resolution_steps"])[:240], "similarity": round(c["kb_sim"], 3),
                    "reason": "approved knowledge article describing the same fix",
                })
            hours = [float(m["resolution_hours"]) for m in c["items"] if m.get("resolution_hours") not in (None, "")]
            steps = kb_link["resolution_steps"] if kb_link else [s.strip().rstrip(".") + "." for s in lead["resolution"].split(". ") if s.strip()]
            paths.append({
                "path_id": f"P{len(paths) + 1}",
                "summary": lead["resolution"].split(". ")[0].rstrip(".") + ".",
                "steps": steps,
                "support_count": len(c["items"]),
                "support_share": round(c["weight"] / total, 3),
                "top_similarity": round(max(m["score"] for m in c["items"]), 3),
                "avg_historical_resolution_hours": round(float(np.mean(hours)), 2) if hours else None,
                "assignment_group": lead["assignment_group"],
                "subcategory": lead["subcategory"],
                "kb_id": kb_link["kb_id"] if kb_link else None,
                "evidence": ev,
            })

        # KB-only path when an approved article matches but historical tickets do not support it
        for a in kb_hits:
            if a["kb_id"] in used_kb or a["score"] < 0.35 or len(paths) >= max_paths:
                continue
            paths.append({
                "path_id": f"P{len(paths) + 1}", "summary": a["resolution_steps"][0], "steps": a["resolution_steps"],
                "support_count": 0, "support_share": 0.0, "top_similarity": a["score"],
                "avg_historical_resolution_hours": None, "assignment_group": a["assignment_group"],
                "subcategory": a["subcategory"], "kb_id": a["kb_id"],
                "evidence": [{"source_type": "kb", "source_id": a["kb_id"], "title": a["title"],
                              "excerpt": " ".join(a["resolution_steps"])[:240], "similarity": a["score"],
                              "reason": "; ".join(a["reasons"]) or "approved knowledge article"}],
                "kb_only": True,
            })
        return {"paths": paths, "evidence_tickets_used": len(evidence),
                "skipped_low_quality_notes": skipped_low_quality}
