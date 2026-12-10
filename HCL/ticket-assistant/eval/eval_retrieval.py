"""Duplicate retrieval (FR-02, FR-07). Owner: retrieval member.

Recall@5 and MRR@5 against duplicate_group_id for BM25, dense, hybrid and
hybrid + rerank. Recall@5 here is the hit rate: the share of test queries with at
least one true duplicate in the top 5 (each query has ~15 duplicates in the index,
so we also report Precision@5). Also measures how often a hard negative ranks
above the first true duplicate, and the precision of the duplicate flag.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from core import config  # noqa: E402
from retrieval import Retriever, load_reranker  # noqa: E402
from eval.common import RESULTS, backends, labels, load_split, write_json  # noqa: E402

PROBES = Path(__file__).resolve().parent / "paraphrase_probes.json"
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
MODE_LABEL = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + rerank"}


def main() -> None:
    test = load_split("test")
    lab = labels()
    r = Retriever.load()
    r.reranker = load_reranker()
    th = config.load_thresholds()
    decoys_in_index = {}
    for d in r.docs:
        dec = lab[d["ticket_id"]].get("decoy_of")
        if dec:
            decoys_in_index.setdefault(dec, set()).add(d["ticket_id"])

    per_query = []
    agg = {m: {"hit": [], "rr": [], "p": [], "hn_above": [], "hn_top5": []} for m in MODES}
    flag = {"tp": 0, "fp": 0, "fn": 0}
    for t in test:
        g = t.get("duplicate_group_id") or ""
        q = r.query_info(t["title"], t["description"])
        row = {"ticket_id": t["ticket_id"], "kind": lab[t["ticket_id"]]["kind"], "group": g}
        for m in MODES:
            res = r.search(q, k=config.RERANK_TOP, mode=m, th=th)
            if m == "hybrid_rerank":  # duplicate flag precision over every test query
                for x in res[:5]:
                    same = bool(g.startswith("T") and x["duplicate_group_id"] == g)
                    if x["is_duplicate"] and same:
                        flag["tp"] += 1
                    elif x["is_duplicate"]:
                        flag["fp"] += 1
                    elif same:
                        flag["fn"] += 1
            if not g.startswith("T"):
                continue
            ranks = [i for i, x in enumerate(res, 1) if x["duplicate_group_id"] == g]
            first = ranks[0] if ranks else None
            top5 = [x["duplicate_group_id"] == g for x in res[:5]]
            agg[m]["hit"].append(1.0 if first and first <= 5 else 0.0)
            agg[m]["rr"].append(1.0 / first if first and first <= 5 else 0.0)
            agg[m]["p"].append(sum(top5) / 5)
            row[f"{m}_first_dup_rank"] = first
            decoys = decoys_in_index.get(g, set())
            if decoys:
                hn_ranks = [i for i, x in enumerate(res, 1) if x["id"] in decoys]
                hn_rank = hn_ranks[0] if hn_ranks else None
                agg[m]["hn_above"].append(1.0 if hn_rank and (first is None or hn_rank < first) else 0.0)
                agg[m]["hn_top5"].append(1.0 if hn_rank and hn_rank <= 5 else 0.0)
                row[f"{m}_hard_negative_rank"] = hn_rank
        per_query.append(row)

    # Hand-written paraphrase probes: the test split is template-generated and near ceiling,
    # so these 25 queries avoid each template's wording to show where the methods differ.
    probes = json.loads(PROBES.read_text(encoding="utf-8"))
    probe_agg = {m: {"hit": [], "rr": []} for m in MODES}
    probe_rows = []
    for pq in probes:
        q = r.query_info(pq["title"], pq["description"])
        row = {"group": pq["group"], "title": pq["title"]}
        for m in MODES:
            res = r.search(q, k=config.RERANK_TOP, mode=m, th=th)
            ranks = [i for i, x in enumerate(res, 1) if x["duplicate_group_id"] == pq["group"]]
            first = ranks[0] if ranks else None
            probe_agg[m]["hit"].append(1.0 if first and first <= 5 else 0.0)
            probe_agg[m]["rr"].append(1.0 / first if first and first <= 5 else 0.0)
            row[f"{m}_first_dup_rank"] = first
        probe_rows.append(row)
    write_json("retrieval_probes.json", probe_rows)

    summary = {}
    for m in MODES:
        a = agg[m]
        summary[m] = {"recall@5": round(float(np.mean(a["hit"])), 4), "mrr@5": round(float(np.mean(a["rr"])), 4),
                      "precision@5": round(float(np.mean(a["p"])), 4), "n_queries": len(a["hit"]),
                      "hard_negative_above_first_duplicate": round(float(np.mean(a["hn_above"])), 4) if a["hn_above"] else None,
                      "hard_negative_in_top5": round(float(np.mean(a["hn_top5"])), 4) if a["hn_top5"] else None,
                      "n_queries_with_decoy_in_index": len(a["hn_above"]),
                      "probe_recall@5": round(float(np.mean(probe_agg[m]["hit"])), 4),
                      "probe_mrr@5": round(float(np.mean(probe_agg[m]["rr"])), 4),
                      "n_probes": len(probes)}
    prec = flag["tp"] / max(1, flag["tp"] + flag["fp"])
    rec = flag["tp"] / max(1, flag["tp"] + flag["fn"])
    out = {"methods": summary,
           "duplicate_flag": {"threshold": th["dup_threshold"], "precision": round(prec, 4), "recall_in_top5": round(rec, 4),
                              **flag},
           "fusion": {k: th[k] for k in ("w_bm25", "w_dense", "service_boost")},
           "backends": backends(),
           "hybrid_beats_bm25": [q["ticket_id"] for q in per_query
                                 if q.get("hybrid_rerank_first_dup_rank") and (q.get("bm25_first_dup_rank") or 99) > q["hybrid_rerank_first_dup_rank"]]}
    write_json("retrieval.json", out)
    write_json("retrieval_per_query.json", per_query)
    with open(RESULTS / "retrieval_methods.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "recall@5", "mrr@5", "precision@5", "hard_negative_above_first_duplicate",
                    "hard_negative_in_top5", "probe_recall@5", "probe_mrr@5"])
        for m in MODES:
            s = summary[m]
            w.writerow([MODE_LABEL[m], s["recall@5"], s["mrr@5"], s["precision@5"], s["hard_negative_above_first_duplicate"],
                        s["hard_negative_in_top5"], s["probe_recall@5"], s["probe_mrr@5"]])

    # Chart: one measure per panel, no dual axis.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), dpi=150)
    names = [MODE_LABEL[m] for m in MODES]
    for ax, key, title in [(axes[0], "mrr@5", "Test split MRR@5 (higher is better)"),
                           (axes[1], "probe_mrr@5", f"Paraphrase probes MRR@5 (n={len(probes)})"),
                           (axes[2], "hard_negative_in_top5", "Hard negative in top 5 (lower is better)")]:
        vals = [summary[m][key] or 0 for m in MODES]
        bars = ax.barh(names, vals, color="#257de0", height=0.5)
        ax.set_xlim(0, 1.15 if key != "hard_negative_in_top5" else max(0.1, 1.4 * max(vals)))
        for b, v in zip(bars, vals):
            ax.text(v + 0.01 * ax.get_xlim()[1], b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8, color="#191919")
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "retrieval_methods.png")
    plt.close(fig)

    for m in MODES:
        s = summary[m]
        print(f"{MODE_LABEL[m]:16s} R@5 {s['recall@5']:.3f}  MRR@5 {s['mrr@5']:.3f}  P@5 {s['precision@5']:.3f}  "
              f"HN>dup {s['hard_negative_above_first_duplicate']}  HN@5 {s['hard_negative_in_top5']}  "
              f"| probes R@5 {s['probe_recall@5']:.2f} MRR@5 {s['probe_mrr@5']:.3f}")
    print(f"duplicate flag @ {th['dup_threshold']}: precision {prec:.3f}, recall in top-5 {rec:.3f}")


if __name__ == "__main__":
    main()
