"""FR-01 Ticket classification: subcategory (-> category via taxonomy) and priority, with confidence + explanation."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .priority import assess_priority
from .text import ticket_text


def _features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, stop_words="english")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=40000)),
    ])


class TicketClassifier:
    """Hierarchical: one model predicts subcategory; category probability = sum of its subcategories' probabilities,
    so category and subcategory are always consistent with the taxonomy."""

    def __init__(self, taxonomy: dict):
        self.sub_to_cat = {s: c for c, subs in taxonomy["categories"].items() for s in subs}
        self.feat_sub = _features()
        self.feat_pri = _features()
        self.m_sub = LogisticRegression(C=8, max_iter=3000)
        self.m_pri = LogisticRegression(C=4, max_iter=3000, class_weight="balanced")

    def fit(self, rows):
        X_text = [ticket_text(r, with_meta=True) for r in rows]
        Xs = self.feat_sub.fit_transform(X_text)
        self.m_sub.fit(Xs, [r["subcategory"] for r in rows])
        Xp = self.feat_pri.fit_transform(X_text)
        self.m_pri.fit(Xp, [r["priority"] for r in rows])
        self._word_names = np.array([n.split("__", 1)[1] for n in self.feat_sub.get_feature_names_out()])
        self._is_word = np.array([n.startswith("word__") for n in self.feat_sub.get_feature_names_out()])
        return self

    def predict(self, ticket: dict) -> dict:
        text = ticket_text(ticket, with_meta=True)
        xs = self.feat_sub.transform([text])
        p_sub = self.m_sub.predict_proba(xs)[0]
        subs = self.m_sub.classes_
        order = np.argsort(-p_sub)
        cat_p = {}
        for s, p in zip(subs, p_sub):
            c = self.sub_to_cat[s]
            cat_p[c] = cat_p.get(c, 0) + float(p)
        cats = sorted(cat_p.items(), key=lambda kv: -kv[1])
        top_sub = subs[order[0]]

        xp = self.feat_pri.transform([text])
        p_pri = self.m_pri.predict_proba(xp)[0]
        pri_order = np.argsort(-p_pri)

        # explanation: word n-grams that pushed the predicted subcategory up
        cls_idx = list(subs).index(top_sub)
        contrib = xs.toarray()[0] * self.m_sub.coef_[cls_idx]
        mask = (contrib > 0) & self._is_word
        idx = np.argsort(-contrib)[: 40]
        terms = [str(self._word_names[i]) for i in idx if mask[i] and "svc_" not in self._word_names[i]
                 and "env_" not in self._word_names[i]][:6]

        ml_pri, ml_pri_p = str(self.m_pri.classes_[pri_order[0]]), float(p_pri[pri_order[0]])
        rule = assess_priority(f"{ticket.get('title', '')}. {ticket.get('description', '')}", ticket.get("environment"), str(top_sub))
        if rule:
            pri, pri_p, pri_src = rule["priority"], 0.85 if rule["priority"] == ml_pri else 0.7, "policy"
        else:
            pri, pri_p, pri_src = ml_pri, ml_pri_p, "ml"
        return {
            "category": cats[0][0],
            "category_confidence": round(cats[0][1], 3),
            "subcategory": str(top_sub),
            "subcategory_confidence": round(float(p_sub[order[0]]), 3),
            "priority": pri,
            "priority_confidence": round(pri_p, 3),
            "priority_source": pri_src,
            "priority_rationale": rule["rule"] if rule else f"ML model (no explicit impact stated); p={ml_pri_p:.2f}",
            "priority_ml": ml_pri,
            "alternatives": [
                {"subcategory": str(subs[i]), "category": self.sub_to_cat[subs[i]], "p": round(float(p_sub[i]), 3)}
                for i in order[1:4]
            ],
            "category_distribution": [{"category": c, "p": round(p, 3)} for c, p in cats[:4]],
            "explanation_terms": terms,
        }
