"""FR-09 MTTR tracker. Owner: backend member.

Baseline = mean (resolved_at - created_at) per category over historical tickets.
Assisted = a projection, stated openly: for test tickets whose top-1 match is a
true duplicate and whose confidence is High or Medium, the diagnosis share of
handling time (assumed 40%) drops by 30%, 50% or 70%. Reported as a sensitivity
range, never as a single headline figure.

Measured directly: time from submission to recommendation, and the precision of
the duplicate flag (in the evaluation).
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime
from typing import Optional

from core import config

PREDICTIONS_JSON = config.EVAL_RESULTS / "test_predictions.json"


def _hours(a: str, b: str) -> float:
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 3600


def baseline(tickets: list[dict]) -> dict:
    by: dict[str, list[tuple[float, bool]]] = {}
    for t in tickets:
        if not t.get("resolved_at"):
            continue
        h = _hours(t["created_at"], t["resolved_at"])
        by.setdefault(t["category"], []).append((h, h > t["sla_hours"]))
    out = {}
    for cat, xs in sorted(by.items()):
        hs = [h for h, _ in xs]
        out[cat] = {"n": len(xs), "mean_h": round(statistics.mean(hs), 2), "median_h": round(statistics.median(hs), 2),
                    "sla_breach_rate": round(sum(b for _, b in xs) / len(xs), 3)}
    all_h = [h for xs in by.values() for h, _ in xs]
    all_b = [b for xs in by.values() for _, b in xs]
    out["_all"] = {"n": len(all_h), "mean_h": round(statistics.mean(all_h), 2),
                   "median_h": round(statistics.median(all_h), 2),
                   "sla_breach_rate": round(sum(all_b) / len(all_b), 3)}
    return out


def project(preds: list[dict], share: float = config.MTTR_DIAGNOSIS_SHARE,
            reductions: list[float] = config.MTTR_REDUCTIONS) -> dict:
    """preds: test tickets with category, created_at, resolved_at, sla_hours, top1_true_duplicate, confidence."""
    rows = [p for p in preds if p.get("resolved_at")]
    out: dict = {"assumptions": {"diagnosis_share": share, "reductions": reductions,
                                 "eligible_rule": "top-1 match is a true duplicate and confidence is High or Medium"}}
    cats = sorted({p["category"] for p in rows})
    per_cat = {}
    for cat in cats + ["_all"]:
        xs = [p for p in rows if cat == "_all" or p["category"] == cat]
        if not xs:
            continue
        base = [_hours(p["created_at"], p["resolved_at"]) for p in xs]
        elig = [p.get("top1_true_duplicate") and p.get("confidence") in ("High", "Medium") for p in xs]
        entry = {"n": len(xs), "eligible": int(sum(elig)), "baseline_mean_h": round(statistics.mean(base), 2),
                 "baseline_sla_breach_rate": round(sum(h > p["sla_hours"] for h, p in zip(base, xs)) / len(xs), 3)}
        for r in reductions:
            assisted = [h * (1 - share * r) if e else h for h, e in zip(base, elig)]
            entry[f"assisted_mean_h_{int(r * 100)}"] = round(statistics.mean(assisted), 2)
            entry[f"assisted_sla_breach_rate_{int(r * 100)}"] = round(
                sum(a > p["sla_hours"] for a, p in zip(assisted, xs)) / len(xs), 3)
            entry[f"reduction_pct_{int(r * 100)}"] = round(100 * (1 - statistics.mean(assisted) / statistics.mean(base)), 1)
        per_cat[cat] = entry
    out["by_category"] = per_cat
    return out


def live_stats(rows) -> dict:
    """From the audit DB: time to recommendation (measured) and assisted MTTR where analysts stamped resolution."""
    if not rows:
        return {"analyses": 0}
    ttr = [(r.recommended_at - r.created_at).total_seconds() for r in rows]
    resolved = [r for r in rows if r.resolved_at]
    out = {"analyses": len(rows), "median_time_to_recommendation_s": round(statistics.median(ttr), 2),
           "median_latency_ms": int(statistics.median(r.latency_ms for r in rows)),
           "resolved_with_assistant": len(resolved)}
    if resolved:
        hs = [(r.resolved_at - r.created_at).total_seconds() / 3600 for r in resolved]
        out["live_assisted_mean_h"] = round(statistics.mean(hs), 3)
    by_conf: dict = {}
    for r in rows:
        by_conf[r.confidence] = by_conf.get(r.confidence, 0) + 1
    out["confidence_counts"] = by_conf
    return out


def report(historical: list[dict], live_rows=None) -> dict:
    preds: Optional[list] = json.loads(PREDICTIONS_JSON.read_text(encoding="utf-8")) if PREDICTIONS_JSON.exists() else None
    return {
        "baseline": baseline(historical),
        "projection": project(preds) if preds else None,
        "projection_note": ("Projection, not a measurement: assumes the diagnosis share of handling time "
                            f"is {int(config.MTTR_DIAGNOSIS_SHARE * 100)}% and shows a 30/50/70% reduction range. "
                            "Run `python run.py eval` to compute it on the test split." if preds else
                            "Run `python run.py eval` to compute the projected assisted MTTR on the test split."),
        "live": live_stats(live_rows or []),
    }
