"""FR-02 / FR-07 Hybrid retrieval of similar historical tickets and KB articles.

score = W_SEMANTIC * LSA-cosine  +  W_LEXICAL * TF-IDF-cosine  +  W_META * metadata agreement
then x feedback weight (FR-06 closes the loop). A pure BM25 mode is kept as the keyword baseline for evaluation.
"""
from datetime import datetime

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from . import config as C
from .text import ticket_text, tokens


def _parse(ts):
    try:
        return datetime.fromisoformat(ts) if ts else None
    except ValueError:
        return None


def _date_ok(row, date_from, date_to):
    d = (row.get("created_at") or "")[:10]
    if date_from and d < date_from:
        return False
    if date_to and d > date_to:
        return False
    return True


class HybridIndex:
    def __init__(self, docs: list, text_fn, id_field: str):
        self.docs = docs
        self.id_field = id_field
        self.texts = [text_fn(d) for d in docs]
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
        self.X = self.tfidf.fit_transform(self.texts)
        dim = min(C.LSA_DIM, self.X.shape[1] - 1, len(docs) - 1)
        self.svd = TruncatedSVD(n_components=max(2, dim), random_state=7)
        self.Z = normalize(self.svd.fit_transform(self.X))
        self.bm25 = BM25Okapi([tokens(t) or ["_"] for t in self.texts])
        self.vocab = set(self.tfidf.vocabulary_.keys())
        self.feature_names = self.tfidf.get_feature_names_out()

    def encode(self, text):
        x = self.tfidf.transform([text])
        z = normalize(self.svd.transform(x))
        return x, z

    def scores(self, text):
        x, z = self.encode(text)
        lex = (self.X @ x.T).toarray().ravel()
        sem = np.clip(self.Z @ z.ravel(), 0, 1)
        return lex, sem, x

    def bm25_scores(self, text):
        return self.bm25.get_scores(tokens(text) or ["_"])

    def shared_terms(self, qx, i, n=5):
        """salient terms the query and doc have in common (for the 'reason' shown to analysts)"""
        q = qx.toarray().ravel()
        d = self.X[i].toarray().ravel()
        common = np.where((q > 0) & (d > 0))[0]
        common = sorted(common, key=lambda j: -(q[j] * d[j]))
        return [self.feature_names[j] for j in common[:n]]


class Retriever:
    def __init__(self, tickets: list, kb: list):
        self.tickets = tickets
        self.kb = kb
        self.tix = HybridIndex(tickets, lambda t: ticket_text(t, with_meta=False) + " " + t.get("service", ""), "ticket_id")
        self.kbx = HybridIndex(
            kb, lambda k: f"{k['title']}. {' '.join(k['symptoms'])} {' '.join(k['services'])} {k['subcategory']}", "kb_id")
        self.by_id = {t["ticket_id"]: i for i, t in enumerate(tickets)}

    # ------------------------------------------------------------------
    def search_tickets(self, ticket: dict, predicted: dict = None, role: str = "L1_analyst", filters: dict = None,
                       k: int = C.TOP_K, mode: str = "hybrid", feedback_weights: dict = None, exclude_ids=()):
        filters = filters or {}
        q = ticket_text(ticket) + " " + (ticket.get("service") or "")
        hidden = 0
        if mode == "bm25":
            raw = self.tix.bm25_scores(q)
            mx = raw.max() or 1.0
            final = raw / mx
            lex = sem = meta = rank_key = final
            qx = self.tix.tfidf.transform([q])
        else:
            lex, sem, qx = self.tix.scores(q)
            meta = np.zeros(len(self.tickets))
            svc = (ticket.get("service") or "").lower()
            env = (ticket.get("environment") or "").lower()
            pcat = (predicted or {}).get("category")
            for i, t in enumerate(self.tickets):
                m = 0.0
                if svc and t["service"].lower() == svc:
                    m += 0.5
                if env and t["environment"].lower() == env:
                    m += 0.2
                if pcat and t["category"] == pcat:
                    m += 0.3
                meta[i] = m
            content = C.W_SEMANTIC * sem + C.W_LEXICAL * lex
            # metadata only adds when there is real textual evidence (prevents "same service" alone from matching)
            final = content + C.W_META * meta * np.clip(content / 0.25, 0, 1)
            # BM25 is relative (normalised by the best hit), so it only re-orders candidates;
            # the absolute 'final' score drives labels, thresholds and confidence.
            bm = self.tix.bm25_scores(q)
            rank_key = final + C.W_BM25_RERANK * (bm / (bm.max() or 1.0)) * np.clip(content / 0.25, 0, 1)
            if mode == "lexical":
                final = rank_key = lex
            elif mode == "semantic":
                final = rank_key = sem
        if feedback_weights and mode == "hybrid":
            for tid, w in feedback_weights.items():
                if tid in self.by_id:
                    final[self.by_id[tid]] *= w
                    rank_key[self.by_id[tid]] *= w

        order = np.argsort(-rank_key)
        created = _parse(ticket.get("created_at"))
        results = []
        for i in order:
            t = self.tickets[i]
            if t["ticket_id"] in exclude_ids:
                continue
            if t.get("confidential") == "yes" and role not in C.PRIVILEGED_ROLES:
                hidden += 1
                continue
            if not self._passes(t, filters):
                continue
            s = float(final[i])
            if s < 0.05:
                break
            results.append(self._explain(t, i, s, float(lex[i]), float(sem[i]), ticket, created, qx))
            if len(results) >= k:
                break
        return results, hidden

    def _passes(self, t, f):
        for key, field in [("application", "service"), ("category", "category"), ("status", "status"),
                           ("assignment_group", "assignment_group"), ("environment", "environment"),
                           ("subcategory", "subcategory"), ("priority", "priority")]:
            v = f.get(key)
            if v and t.get(field) != v:
                return False
        return _date_ok(t, f.get("date_from"), f.get("date_to"))

    def _explain(self, t, i, score, lex, sem, q, q_created, qx):
        reasons = []
        shared = self.tix.shared_terms(qx, i)
        if shared:
            reasons.append("shared symptoms/terms: " + ", ".join(f"'{s}'" for s in shared))
        if q.get("service") and t["service"].lower() == q["service"].lower():
            reasons.append(f"same affected service ({t['service']})")
        if q.get("environment") and t["environment"] == q.get("environment"):
            reasons.append(f"same environment ({t['environment']})")
        if sem - lex > 0.25:
            reasons.append("semantically similar wording (not just keyword overlap)")
        hours_apart = None
        tc = _parse(t["created_at"])
        if q_created and tc:
            hours_apart = abs((q_created - tc).total_seconds()) / 3600
        same_svc = (not q.get("service")) or t["service"].lower() == q["service"].lower()
        in_window = hours_apart is not None and hours_apart <= C.DUPLICATE_WINDOW_H
        if score >= C.DUPLICATE_SCORE and same_svc and in_window:
            label = "DUPLICATE"  # same live issue: link to parent instead of working it separately
            reasons.append(f"raised {hours_apart:.1f}h apart on the same service - likely the same live incident")
        elif score >= C.STRONG_DUPLICATE_SCORE:
            label = "RECURRING"  # same issue seen before: reuse fix, candidate for problem management
        elif score >= C.RELATED_SCORE:
            label = "RELATED"
        else:
            label = "WEAK"
        if t.get("resolution") and t["status"] in ("Resolved", "Closed"):
            reasons.append(f"resolved in {t.get('resolution_hours')}h")
        return {
            "ticket_id": t["ticket_id"], "title": t["title"], "excerpt": t["description"][:220],
            "service": t["service"], "environment": t["environment"], "category": t["category"],
            "subcategory": t["subcategory"], "priority": t["priority"], "status": t["status"],
            "assignment_group": t["assignment_group"], "created_at": t["created_at"],
            "resolution": t.get("resolution", ""), "resolution_hours": t.get("resolution_hours"),
            "incident_id": t.get("incident_id", ""), "confidential": t.get("confidential") == "yes",
            "score": round(score, 3), "lexical": round(lex, 3), "semantic": round(sem, 3),
            "match_type": label, "reasons": reasons,
        }

    # ------------------------------------------------------------------
    def search_kb(self, ticket: dict, predicted: dict = None, k: int = 3):
        q = ticket_text(ticket) + " " + (ticket.get("service") or "")
        lex, sem, qx = self.kbx.scores(q)
        final = C.W_SEMANTIC * sem + C.W_LEXICAL * lex
        if predicted:
            for i, a in enumerate(self.kb):
                if a["subcategory"] == predicted.get("subcategory"):
                    final[i] += 0.15
                if ticket.get("service") and ticket["service"] in a["services"]:
                    final[i] += 0.05
        out = []
        for i in np.argsort(-final)[:k]:
            a = self.kb[i]
            shared = self.kbx.shared_terms(qx, i)
            reasons = []
            if shared:
                reasons.append("matches documented symptoms: " + ", ".join(f"'{s}'" for s in shared))
            if predicted and a["subcategory"] == predicted.get("subcategory"):
                reasons.append(f"approved article for predicted subcategory '{a['subcategory']}'")
            out.append({**a, "score": round(float(final[i]), 3), "reasons": reasons})
        return out
