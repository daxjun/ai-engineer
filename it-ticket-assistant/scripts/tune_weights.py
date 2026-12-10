"""Grid-search hybrid retrieval weights on a validation split of the HISTORICAL data (never the test set).
Validation tickets are held out of the index and paraphrased with the same noise model as test-time tickets
(synonyms, typos, missing service); relevant = same root cause."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.engine import load_tickets  # noqa: E402
from app.retriever import Retriever  # noqa: E402
from app.text import ticket_text  # noqa: E402
import json  # noqa: E402
from app import config as C  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from generate_data import make_hard  # noqa: E402

tickets = load_tickets()
rng = random.Random(0)
val_idx = set(rng.sample(range(len(tickets)), 150))
train = [t for i, t in enumerate(tickets) if i not in val_idx]
val = [make_hard(rng, dict(t)) for i, t in enumerate(tickets) if i in val_idx]
R = Retriever(train, json.loads(C.KB_JSON.read_text()))
rc = np.array([t["root_cause_id"] for t in train])
svc = np.array([t["service"].lower() for t in train])
cache = []
for q in val:
    text = ticket_text(q) + " " + q["service"]
    lex, sem, _ = R.tix.scores(text)
    bm = R.tix.bm25_scores(text)
    bm = bm / (bm.max() or 1)
    meta = (svc == q["service"].lower()).astype(float) if q["service"] else np.zeros(len(svc))
    cache.append((lex, sem, bm, meta, rc == q["root_cause_id"]))

best = []
for ws in np.arange(0, 1.01, 0.1):
    for wl in np.arange(0, 1.01 - ws, 0.1):
        wb = 1 - ws - wl
        for wm in (0, 0.1, 0.2):
            p5 = np.mean([rel[np.argsort(-(ws * s + wl * l + wb * b + wm * m))[:5]].mean() for l, s, b, m, rel in cache])
            best.append((round(p5, 4), round(ws, 1), round(wl, 1), round(wb, 1), wm))
best.sort(reverse=True)
print("P@5, w_sem, w_tfidf, w_bm25, w_meta")
for b in best[:8]:
    print(b)
print("bm25 only:", [b for b in best if b[1] == 0 and b[2] == 0 and b[4] == 0])
