"""Split tickets 70/15/15 by time, separately within each priority. Owner: backend member (data pipeline).

Train fits the classifiers. Validation tunes the confidence thresholds and the
retrieval fusion weights. Test is used once, for the final report. Train +
validation form the historical search index; test tickets play the role of new
incoming tickets.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402

FRACTIONS = (0.70, 0.15, 0.15)


def split(tickets: list[dict]) -> dict[str, list[dict]]:
    out = {"train": [], "val": [], "test": []}
    for pr in sorted({t["priority"] for t in tickets}):
        group = sorted((t for t in tickets if t["priority"] == pr), key=lambda t: t["created_at"])
        n = len(group)
        n_train = round(n * FRACTIONS[0])
        n_val = round(n * FRACTIONS[1])
        out["train"] += group[:n_train]
        out["val"] += group[n_train:n_train + n_val]
        out["test"] += group[n_train + n_val:]
    for k in out:
        out[k].sort(key=lambda t: t["ticket_id"])
    return out


def main() -> None:
    tickets = json.loads(config.TICKETS_JSON.read_text(encoding="utf-8"))
    parts = split(tickets)
    config.SPLITS.mkdir(parents=True, exist_ok=True)
    for name, rows in parts.items():
        (config.SPLITS / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
        pr = Counter(t["priority"] for t in rows)
        print(f"{name:5s} {len(rows):4d}  {dict(sorted(pr.items()))}")


if __name__ == "__main__":
    main()
