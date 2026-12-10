"""Score the blind usefulness sheet once the 5 team members have filled it in. Owner: RAG member.

Each rater copies eval/results/usefulness_sheet.csv, fills relevant / actionable /
supported (1-3) and their name in `rater`, and saves it as
eval/results/usefulness_<name>.csv. This script reports the mean per dimension and
inter-rater agreement (Krippendorff's alpha, ordinal).

    python -m eval.score_usefulness
"""
from __future__ import annotations

import csv
import glob
import itertools

import numpy as np

from eval.common import RESULTS, write_json

DIMS = ["relevant_1to3", "actionable_1to3", "supported_1to3"]


def kripp_alpha_ordinal(units: dict[int, list[int]]) -> float:
    """Krippendorff's alpha for ordinal 1-3 ratings (pairable values only)."""
    vals = sorted({v for vs in units.values() for v in vs})
    if len(vals) < 2:
        return float("nan")
    counts = {v: sum(vs.count(v) for vs in units.values() if len(vs) > 1) for v in vals}

    def delta(c: int, k: int) -> float:
        lo, hi = sorted((c, k))
        s = sum(counts[g] for g in vals if lo <= g <= hi) - (counts[lo] + counts[hi]) / 2
        return s ** 2

    do = de = 0.0
    n = sum(counts.values())
    for vs in units.values():
        m = len(vs)
        if m < 2:
            continue
        for a, b in itertools.permutations(range(m), 2):
            do += delta(vs[a], vs[b]) / (m - 1)
    for c, k in itertools.permutations(vals, 2):
        de += counts[c] * counts[k] * delta(c, k)
    do /= n
    de /= n * (n - 1)
    return 1 - do / de if de else float("nan")


def main() -> None:
    files = sorted(glob.glob(str(RESULTS / "usefulness_*.csv")))
    files = [f for f in files if not f.endswith("usefulness_sheet.csv")]
    if not files:
        raise SystemExit("No filled sheets found (eval/results/usefulness_<name>.csv).")
    out = {"raters": len(files)}
    for d in DIMS:
        units: dict[int, list[int]] = {}
        for f in files:
            # utf-8-sig reads files saved by Excel on Windows (BOM) and plain UTF-8 alike
            with open(f, encoding="utf-8-sig", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get(d, "").strip():
                        units.setdefault(int(row["item"]), []).append(int(row[d]))
        allv = [v for vs in units.values() for v in vs]
        out[d] = {"mean": round(float(np.mean(allv)), 3) if allv else None,
                  "krippendorff_alpha": round(kripp_alpha_ordinal(units), 3)}
    write_json("usefulness.json", out)
    print(out)


if __name__ == "__main__":
    main()
