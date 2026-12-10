"""FR-01 classifier. Owner: classification member.

TF-IDF (word 1-2 grams + char 3-5 grams) -> LogisticRegression ->
CalibratedClassifierCV. One model each for category, subcategory and priority.
Input is title + description only (redacted): summaries are LLM-written and do
not exist for a raw incoming ticket, so training on them would leak.

    python -m classification     # train on data/splits/train.json, pick C on val
"""
from __future__ import annotations

import json
import pickle
import re
import time
from typing import Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from core import config
from core.redact import redact
from core.schemas import SUBCAT_TO_CAT, TAXONOMY

FIELDS = ["category", "subcategory", "priority"]
C_GRID = [1.0, 4.0, 16.0]


_PLACEHOLDERS = re.compile(r"\[(EMAIL|PHONE|IP|EMPLOYEE_ID)\]")


def ticket_text(title: str, description: str, already_redacted: bool = False) -> str:
    """Redacted title + description. PII placeholders are dropped: they say nothing about the category."""
    text = f"{title}\n{description}"
    text = text if already_redacted else redact(text).text
    return _PLACEHOLDERS.sub(" ", text)


def _make_model(C: float) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                 lowercase=True, token_pattern=r"(?u)\b\w[\w\-.:]*\w\b|\b\w\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2,
                                 lowercase=True)),
    ])
    lr = LogisticRegression(C=C, max_iter=4000, class_weight="balanced")
    return Pipeline([("feats", feats), ("clf", CalibratedClassifierCV(lr, method="sigmoid", cv=5))])


class TicketClassifier:
    def __init__(self, models: dict, meta: dict):
        self.models = models
        self.meta = meta

    # ---------------------------------------------------------------- train
    @classmethod
    def train(cls, train: list[dict], val: Optional[list[dict]] = None, verbose: bool = True) -> "TicketClassifier":
        X = [ticket_text(t["title"], t["description"]) for t in train]
        Xv = [ticket_text(t["title"], t["description"]) for t in val] if val else None
        models, meta = {}, {"trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "C": {}, "val_macro_f1": {},
                            "n_train": len(train)}
        for f in FIELDS:
            y = [t[f] for t in train]
            best = (None, -1.0, None)
            for C in (C_GRID if val else [4.0]):
                m = _make_model(C).fit(X, y)
                score = f1_score([t[f] for t in val], m.predict(Xv), average="macro") if val else 0.0
                if score > best[1]:
                    best = (C, score, m)
            models[f] = best[2]
            meta["C"][f], meta["val_macro_f1"][f] = best[0], round(best[1], 4)
            if verbose:
                print(f"  {f:12s} C={best[0]:<5} val macro-F1={best[1]:.3f}")
        meta["version"] = f"tfidf-lr-cal-{meta['trained_at']}"
        return cls(models, meta)

    def save(self, path=config.MODELS_PKL) -> None:
        with open(path, "wb") as fh:
            pickle.dump({"models": self.models, "meta": self.meta}, fh)

    @classmethod
    def load(cls, path=config.MODELS_PKL) -> "TicketClassifier":
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        return cls(d["models"], d["meta"])

    # ---------------------------------------------------------------- predict
    def predict_proba(self, field: str, texts: list[str]) -> tuple[list[str], np.ndarray]:
        m = self.models[field]
        return list(m.classes_), m.predict_proba(texts)

    def predict(self, texts: list[str]) -> list[dict]:
        """texts: redacted "title\ndescription" strings. Returns core.interfaces.ClassificationResult dicts."""
        texts = [_PLACEHOLDERS.sub(" ", t) for t in texts]  # idempotent with ticket_text()
        out = [dict() for _ in texts]
        cat_classes, cat_p = self.predict_proba("category", texts)
        sub_classes, sub_p = self.predict_proba("subcategory", texts)
        pr_classes, pr_p = self.predict_proba("priority", texts)
        for i in range(len(texts)):
            ci = int(np.argmax(cat_p[i]))
            cat = cat_classes[ci]
            out[i]["category"] = _field(cat, float(cat_p[i][ci]), cat_classes, cat_p[i])
            # Keep the hierarchy consistent: best subcategory under the predicted category.
            allowed = [j for j, s in enumerate(sub_classes) if SUBCAT_TO_CAT.get(s) == cat]
            sj = max(allowed, key=lambda j: sub_p[i][j]) if allowed else int(np.argmax(sub_p[i]))
            out[i]["subcategory"] = _field(sub_classes[sj], float(sub_p[i][sj]), sub_classes, sub_p[i])
            pj = int(np.argmax(pr_p[i]))
            out[i]["priority"] = _field(pr_classes[pj], float(pr_p[i][pj]), pr_classes, pr_p[i])
            out[i]["top_terms"] = self.top_terms(texts[i], cat)
        return out

    def top_terms(self, text: str, label: str, k: int = 5) -> list[str]:
        """Word features that pushed the category model toward `label`."""
        pipe = self.models["category"]
        word_vec = pipe.named_steps["feats"].transformer_list[0][1]
        cal = pipe.named_steps["clf"]
        classes = list(cal.classes_)
        ci = classes.index(label)
        coefs = []
        for cc in cal.calibrated_classifiers_:
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator")
            est_classes = list(est.classes_)
            if label in est_classes:
                coefs.append(est.coef_[est_classes.index(label)])
        if not coefs:
            return []
        coef = np.mean(coefs, axis=0)[: len(word_vec.vocabulary_)]
        x = word_vec.transform([text]).toarray()[0]
        contrib = x * coef
        names = word_vec.get_feature_names_out()
        _ = ci
        out = []
        for j in np.argsort(-contrib):
            if contrib[j] <= 0 or len(out) >= k:
                break
            toks = str(names[j]).split()
            if all(t in ENGLISH_STOP_WORDS or len(t) < 2 for t in toks):
                continue  # "in to", "my" explain nothing to an analyst
            out.append(str(names[j]))
        return out


def _field(label: str, conf: float, classes: list[str], probs: np.ndarray) -> dict:
    order = np.argsort(-probs)[:3]
    return {"label": label, "confidence": round(conf, 4),
            "alternatives": [(classes[j], round(float(probs[j]), 4)) for j in order]}


def main() -> None:
    train = json.loads((config.SPLITS / "train.json").read_text(encoding="utf-8"))
    val = json.loads((config.SPLITS / "val.json").read_text(encoding="utf-8"))
    print(f"training on {len(train)} tickets (C picked on {len(val)} validation tickets)")
    clf = TicketClassifier.train(train, val)
    clf.save()
    print(f"saved -> {config.MODELS_PKL.relative_to(config.ROOT)}")
    _ = TAXONOMY


if __name__ == "__main__":
    main()
