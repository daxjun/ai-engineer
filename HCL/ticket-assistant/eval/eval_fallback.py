"""Confidence and fallback (FR-05), traceability (FR-03/04), latency. Owner: RAG member.

Runs the full /analyze pipeline on every test ticket plus 20 hand-written
out-of-scope tickets, then reports:
  * escalation (Low) rate on vague/general and out-of-scope tickets
  * false-escalation rate on normal tickets
  * the confidence distribution by ticket type, and how often High is right
  * traceability: % of recommendation steps whose source_id was retrieved
  * latency
It also writes test_predictions.json for the MTTR projection and the worked
examples, and a blind usefulness-scoring sheet for the 5 team members.
"""
from __future__ import annotations

import csv
import random
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from core import config  # noqa: E402
from backend.pipeline import Resources, analyze_dict  # noqa: E402
from eval.common import KIND_LABEL, RESULTS, backends, labels, load_split, out_of_scope, write_json  # noqa: E402

STATUS = {"High": "#0aac23", "Medium": "#fbb315", "Low": "#f18a59"}


def main() -> None:
    test = load_split("test")
    lab = labels()
    res = Resources.load()
    th = config.load_thresholds()
    records = []
    items = [(t, lab[t["ticket_id"]]["kind"]) for t in test] + [(o, "out_of_scope") for o in out_of_scope()]
    for t, kind in items:
        a = analyze_dict({"title": t["title"], "description": t["description"],
                          "ticket_id": t.get("ticket_id")}, res, th=th)
        rec = a["recommendation"]
        top = a["similar_tickets_raw"][0] if a["similar_tickets_raw"] else None
        g = t.get("duplicate_group_id") or ""
        sources = set(a["_internals"]["sources"])
        steps = [s for p in rec["paths"] for s in p["steps"]]
        records.append({
            "ticket_id": t.get("ticket_id") or f"OOS-{len(records)}", "kind": kind, "title": t["title"],
            "category": t.get("category"), "true_priority": t.get("priority"),
            "pred_category": a["classification"]["category"]["label"],
            "pred_priority": a["classification"]["priority"]["label"],
            "confidence": rec["overall_confidence"], "generator": rec["generator"],
            "escalated": rec["overall_confidence"] == "Low",
            "fallback_to": (rec.get("fallback") or {}).get("to"),
            "ask_for": (rec.get("fallback") or {}).get("ask_for"),
            "human_review": rec["human_review_required"],
            "top1_id": top["id"] if top else None, "top1_score": top["score"] if top else None,
            "top1_true_duplicate": bool(top and g.startswith("T") and top["duplicate_group_id"] == g),
            "n_steps": len(steps), "steps_cited_valid": sum(1 for s in steps if s["source_id"] in sources),
            "dropped_steps": rec["dropped_steps"], "latency_ms": a["latency_ms"],
            "created_at": t.get("created_at"), "resolved_at": t.get("resolved_at"), "sla_hours": t.get("sla_hours"),
            "signals": a["signals"], "reasons": rec["reasons"], "analysis": a if kind != "out_of_scope" else None,
        })

    def rate(rs, key="escalated"):
        return round(sum(r[key] for r in rs) / len(rs), 4) if rs else None

    normal = [r for r in records if r["kind"] == "variant"]
    vague = [r for r in records if r["kind"] == "general"]
    oos = [r for r in records if r["kind"] == "out_of_scope"]
    hn = [r for r in records if r["kind"] == "hard_negative"]
    high = [r for r in records if r["confidence"] == "High"]
    n_steps = sum(r["n_steps"] for r in records)
    dist = {}
    for r in records:
        d = dist.setdefault(KIND_LABEL[r["kind"]], {"High": 0, "Medium": 0, "Low": 0})
        d[r["confidence"]] += 1
    lat = [r["latency_ms"] for r in records]
    out = {
        "backends": backends(),
        "thresholds": {k: v for k, v in th.items() if not k.startswith("_")},
        "n": {"normal": len(normal), "hard_negative": len(hn), "vague_general": len(vague), "out_of_scope": len(oos)},
        "escalation_rate_vague_general": rate(vague),
        "escalation_rate_out_of_scope": rate(oos),
        "escalation_rate_vague_general_plus_oos": rate(vague + oos),
        "escalation_rate_hard_negative": rate(hn),
        "false_escalation_rate_normal": rate(normal),
        "false_escalation_rate_normal_with_correct_top1": rate([r for r in normal if r["top1_true_duplicate"]]),
        "high_count": len(high),
        "high_precision_top1_true_duplicate": round(sum(r["top1_true_duplicate"] for r in high) / len(high), 4) if high else None,
        "high_non_normal": sum(1 for r in high if r["kind"] != "variant"),
        "confidence_by_type": dist,
        "traceability_pct_steps_valid_source": round(100 * sum(r["steps_cited_valid"] for r in records) / n_steps, 2) if n_steps else None,
        "n_recommendation_steps": n_steps,
        "dropped_steps_total": sum(r["dropped_steps"] for r in records),
        "generators": {g: sum(1 for r in records if r["generator"] == g) for g in {r["generator"] for r in records}},
        "latency_ms_median": int(statistics.median(lat)), "latency_ms_p95": int(sorted(lat)[int(0.95 * len(lat)) - 1]),
        "p1_human_review_flagged": f"{sum(r['human_review'] for r in records if r['true_priority'] == 'P1')}/"
                                   f"{sum(1 for r in records if r['true_priority'] == 'P1')}",
        "oos_categories": {c: sum(1 for r in oos if r["pred_category"] == c) for c in {r["pred_category"] for r in oos}},
        "not_escalated_examples": [{"kind": r["kind"], "title": r["title"], "confidence": r["confidence"],
                                    "signals": {k: r["signals"][k] for k in ("cat_prob", "top1", "agree")}}
                                   for r in vague + oos + hn if not r["escalated"]][:12],
        "false_escalations": [{"ticket_id": r["ticket_id"], "title": r["title"], "reasons": r["reasons"]}
                              for r in normal if r["escalated"]],
    }
    write_json("fallback.json", out)
    # Compact predictions for MTTR + worked examples (full analyses kept for the examples).
    write_json("test_predictions.json", [{k: v for k, v in r.items() if k not in ("analysis",)}
                                         for r in records if r["kind"] != "out_of_scope"])
    write_json("test_analyses.json", {r["ticket_id"]: r["analysis"] for r in records if r["analysis"]})

    # Blind usefulness sheet: 20 normal + hard-negative test tickets, generator hidden.
    rng = random.Random(7)
    pick = rng.sample([r for r in records if r["kind"] in ("variant", "hard_negative") and r["analysis"]], 20)
    with open(RESULTS / "usefulness_sheet.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "ticket_title", "recommended_steps", "relevant_1to3", "actionable_1to3", "supported_1to3",
                    "rater"])
        for i, r in enumerate(pick, 1):
            steps = " | ".join(f"{s['text']} [{s['source_id']}]" for s in (r["analysis"]["recommendation"]["steps"] or []))
            w.writerow([i, r["title"], steps, "", "", "", ""])

    # Confidence distribution chart: 100% stacked bars, status colours with labels.
    types = list(dist)
    fig, ax = plt.subplots(figsize=(7, 2.6), dpi=150)
    left = [0.0] * len(types)
    for lvl in ("High", "Medium", "Low"):
        vals = [100 * dist[t][lvl] / max(1, sum(dist[t].values())) for t in types]
        ax.barh(types, vals, left=left, color=STATUS[lvl], edgecolor="white", linewidth=2, height=0.55, label=lvl)
        for i, v in enumerate(vals):
            if v >= 9:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7, color="#191919")
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of tickets", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    ax.set_title("Confidence by ticket type (test split + 20 out-of-scope)", fontsize=9, loc="left", pad=18)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "confidence_distribution.png")
    plt.close(fig)

    print(f"escalation: vague/general {out['escalation_rate_vague_general']}, out-of-scope "
          f"{out['escalation_rate_out_of_scope']}, hard negatives {out['escalation_rate_hard_negative']}; "
          f"false escalation on normal {out['false_escalation_rate_normal']}")
    print(f"High: {len(high)} tickets, top-1 true duplicate {out['high_precision_top1_true_duplicate']}, "
          f"non-normal in High {out['high_non_normal']}")
    print(f"traceability {out['traceability_pct_steps_valid_source']}% of {n_steps} steps; latency median "
          f"{out['latency_ms_median']} ms, p95 {out['latency_ms_p95']} ms")
    print(f"distribution: {dist}")


if __name__ == "__main__":
    main()
