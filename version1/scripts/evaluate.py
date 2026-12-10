"""Offline evaluation against the labelled, held-out test set.

Produces reports/eval_results.json and reports/EVALUATION.md
Run:  python scripts/evaluate.py
"""
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import accuracy_score, f1_score, classification_report  # noqa: E402

from app import config as C  # noqa: E402
from app.engine import Engine  # noqa: E402

# ---- MTTR simulation assumptions (explicit, tunable) ----
DIAGNOSIS_SHARE = 0.40   # share of manual handling time spent on triage, searching history/KB and diagnosis
REVIEW_OVERHEAD_H = 0.10  # analyst time to read and verify the recommendation
WRONG_FIX_PENALTY_H = 0.50  # time lost when a confidently-wrong recommendation is tried first


def load_test():
    with open(C.DATA_DIR / "test_tickets.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ndcg(rels, k=5):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, max(1, sum(rels)))))
    return dcg / ideal if ideal else 0.0


def main():
    t0 = time.time()
    eng = Engine(store=None)
    hist = eng.tickets
    rc_of = {t["ticket_id"]: t["root_cause_id"] for t in hist}
    inc_of = {t["ticket_id"]: t["incident_id"] for t in hist}
    rc_kb = {a["root_cause_id"]: a["kb_id"] for a in eng.kb}
    test = load_test()
    normal = [t for t in test if t["expected_escalation"] == "no"]
    adversarial = [t for t in test if t["expected_escalation"] == "yes"]

    # ---------------- run the full pipeline once per ticket ----------------
    results, lat = {}, []
    for t in test:
        r = eng.analyze(t, role="admin", persist=False, use_llm=False)
        results[t["ticket_id"]] = r
        lat.append(r["latency_ms"])

    # ---------------- 1. classification ----------------
    cls = {}
    for field, key in [("category", "category"), ("subcategory", "subcategory"), ("priority", "priority")]:
        y = [t[field] for t in normal]
        p = [results[t["ticket_id"]]["classification"][key] for t in normal]
        cls[field] = {"accuracy": round(accuracy_score(y, p), 3), "macro_f1": round(f1_score(y, p, average="macro"), 3),
                      "n": len(y)}
        if field == "priority":
            rep = classification_report(y, p, output_dict=True, zero_division=0)
            cls[field]["per_class_recall"] = {k: round(rep[k]["recall"], 3) for k in ("P1", "P2", "P3", "P4") if k in rep}
            high = [(a, b) for a, b in zip(y, p) if a in ("P1", "P2")]
            cls[field]["under_prioritised_rate_P1_P2"] = round(sum(1 for a, b in high if b in ("P3", "P4")) / max(1, len(high)), 3)
    conf_pairs = Counter()
    cat_conf = defaultdict(Counter)
    errors_cls = []
    for t in normal:
        c = results[t["ticket_id"]]["classification"]
        cat_conf[t["category"]][c["category"]] += 1
        if c["subcategory"] != t["subcategory"]:
            conf_pairs[(t["subcategory"], c["subcategory"])] += 1
            errors_cls.append({"ticket": t["ticket_id"], "title": t["title"], "true": t["subcategory"],
                               "pred": c["subcategory"], "p": c["subcategory_confidence"]})
    cls["top_subcategory_confusions"] = [{"true": a, "pred": b, "count": n} for (a, b), n in conf_pairs.most_common(8)]
    cls["category_confusion_matrix"] = {k: dict(v) for k, v in cat_conf.items()}

    # ---------------- 2. retrieval (hybrid vs keyword baselines) ----------------
    retrieval = {}
    errors_ret = []
    for mode in ["bm25", "lexical", "semantic", "hybrid"]:
        p5, mrr, nd, dup_hit, dup_n = [], [], [], 0, 0
        for t in normal:
            if mode == "hybrid":
                ms = results[t["ticket_id"]]["similar_tickets"]
            else:
                ms, _ = eng.retriever.search_tickets(t, results[t["ticket_id"]]["classification"], role="admin", mode=mode)
            rels = [1 if rc_of[m["ticket_id"]] == t["root_cause_id"] else 0 for m in ms]
            p5.append(sum(rels[:5]) / 5)
            mrr.append(next((1 / (i + 1) for i, r in enumerate(rels) if r), 0))
            nd.append(ndcg(rels))
            if t["incident_id"]:
                dup_n += 1
                if any(inc_of[m["ticket_id"]] == t["incident_id"] for m in ms[:3]):
                    dup_hit += 1
            if mode == "hybrid" and rels and rels[0] == 0:
                errors_ret.append({"ticket": t["ticket_id"], "title": t["title"], "true_rc": t["root_cause_id"],
                                   "top1": ms[0]["ticket_id"], "top1_title": ms[0]["title"], "top1_rc": rc_of[ms[0]["ticket_id"]],
                                   "score": ms[0]["score"]})
        retrieval[mode] = {"precision_at_5": round(sum(p5) / len(p5), 3), "mrr": round(sum(mrr) / len(mrr), 3),
                           "ndcg_at_5": round(sum(nd) / len(nd), 3),
                           "duplicate_hit_at_3": round(dup_hit / max(1, dup_n), 3), "duplicate_queries": dup_n}
    # duplicate label precision
    dl = [(t, m) for t in normal for m in results[t["ticket_id"]]["similar_tickets"] if m["match_type"] == "DUPLICATE"]
    dup_label = {
        "labelled_duplicate": len(dl),
        "same_incident": sum(1 for t, m in dl if t["incident_id"] and inc_of[m["ticket_id"]] == t["incident_id"]),
        "same_root_cause": sum(1 for t, m in dl if rc_of[m["ticket_id"]] == t["root_cause_id"]),
    }

    # ---------------- 3. resolution usefulness (proxy) ----------------
    top1_ok, top3_ok, kb_ok, with_path = 0, 0, 0, 0
    by_level = defaultdict(lambda: [0, 0])
    for t in normal:
        r = results[t["ticket_id"]]
        paths = r["recommendation"]["paths"]
        lvl = r["confidence"]["level"]

        def path_ok(p):
            ids = [e["source_id"] for e in p["evidence"] if e["source_type"] == "ticket"]
            if ids:
                return Counter(rc_of[i] for i in ids).most_common(1)[0][0] == t["root_cause_id"]
            return p.get("kb_id") == rc_kb.get(t["root_cause_id"])
        ok1 = bool(paths) and path_ok(paths[0])
        if paths:
            with_path += 1
        top1_ok += ok1
        top3_ok += any(path_ok(p) for p in paths[:3])
        kb_ok += bool(paths) and paths[0].get("kb_id") == rc_kb.get(t["root_cause_id"])
        by_level[lvl][0] += ok1
        by_level[lvl][1] += 1
        r["_top1_ok"] = ok1
    n = len(normal)
    resolution = {"top1_path_correct": round(top1_ok / n, 3), "top3_path_contains_correct": round(top3_ok / n, 3),
                  "top1_kb_link_correct": round(kb_ok / n, 3), "tickets_with_a_path": round(with_path / n, 3),
                  "top1_correct_by_confidence_level": {k: {"correct_rate": round(v[0] / v[1], 3), "n": v[1]}
                                                       for k, v in sorted(by_level.items())}}

    # ---------------- 4. confidence & fallback ----------------
    adv_flag = [t for t in adversarial if results[t["ticket_id"]]["confidence"]["level"] == "LOW"]
    adv_detail = [{"ticket": t["ticket_id"], "title": t["title"], "type": t["adversarial_type"],
                   "level": results[t["ticket_id"]]["confidence"]["level"], "action": results[t["ticket_id"]]["confidence"]["action"],
                   "flags": results[t["ticket_id"]]["confidence"]["flags"]} for t in adversarial]
    lv = Counter(results[t["ticket_id"]]["confidence"]["level"] for t in normal)
    fallback = {"adversarial_total": len(adversarial), "adversarial_flagged": len(adv_flag),
                "adversarial_flag_rate": round(len(adv_flag) / len(adversarial), 3),
                "normal_level_distribution": dict(lv), "false_escalation_rate": round(lv.get("LOW", 0) / n, 3),
                "confidently_wrong_rate": round(sum(1 for t in normal if results[t["ticket_id"]]["confidence"]["level"] == "HIGH"
                                                    and not results[t["ticket_id"]]["_top1_ok"]) / n, 3),
                "adversarial_detail": adv_detail}

    # ---------------- 5. traceability ----------------
    trace_paths = [p for t in normal for p in results[t["ticket_id"]]["recommendation"]["paths"]]
    traceability = {
        "paths_with_source_ids": round(sum(1 for p in trace_paths if p["evidence"] and all(e["source_id"] for e in p["evidence"])) / max(1, len(trace_paths)), 3),
        "evidence_items_with_reason": round(sum(1 for p in trace_paths for e in p["evidence"] if e["reason"]) /
                                            max(1, sum(len(p["evidence"]) for p in trace_paths)), 3),
        "classifications_with_explanation_terms": round(sum(1 for t in normal if results[t["ticket_id"]]["classification"]["explanation_terms"]) / n, 3),
    }

    # ---------------- 6. MTTR (replay simulation) ----------------
    hist_hours = defaultdict(list)
    hist_rc = defaultdict(list)
    for h in hist:
        if h["resolution_hours"]:
            hist_hours[(h["root_cause_id"], h["priority"])].append(float(h["resolution_hours"]))
            hist_rc[h["root_cause_id"]].append(float(h["resolution_hours"]))

    def simulate(diag_share):
        base, assisted = [], []
        for t in normal:
            hs = hist_hours.get((t["root_cause_id"], t["priority"])) or hist_rc[t["root_cause_id"]]
            b = sum(hs) / len(hs)
            r = results[t["ticket_id"]]
            lvl, ok = r["confidence"]["level"], r["_top1_ok"]
            if lvl in ("HIGH", "MEDIUM") and ok:
                a = b * (1 - diag_share) + REVIEW_OVERHEAD_H
            elif lvl in ("HIGH", "MEDIUM") and not ok:
                a = b + WRONG_FIX_PENALTY_H
            else:
                a = b + REVIEW_OVERHEAD_H
            base.append(b)
            assisted.append(a)
        bm, am = sum(base) / len(base), sum(assisted) / len(assisted)
        return round(bm, 2), round(am, 2), round(100 * (bm - am) / bm, 1)

    bm, am, red = simulate(DIAGNOSIS_SHARE)
    mttr = {"baseline_mttr_hours": bm, "assisted_mttr_hours": am, "reduction_pct": red,
            "sensitivity": {f"diagnosis_share={d}": dict(zip(["baseline", "assisted", "reduction_pct"], simulate(d)))
                            for d in (0.25, 0.40, 0.55)},
            "method": (f"Replay of {n} held-out test tickets. Manual baseline = mean historical resolution time for the same "
                       f"root cause and priority. With assistant: correct HIGH/MEDIUM recommendation removes the "
                       f"diagnosis/search share ({int(DIAGNOSIS_SHARE * 100)}%) and adds {REVIEW_OVERHEAD_H}h review; a wrong "
                       f"HIGH/MEDIUM recommendation adds a {WRONG_FIX_PENALTY_H}h penalty; LOW/escalated tickets get no "
                       f"benefit (+{REVIEW_OVERHEAD_H}h). Simulation assumptions - to be replaced by live timestamps "
                       f"captured by /api/resolve.")}

    out = {
        "dataset": {"historical_tickets": len(hist), "test_tickets": len(test), "test_normal": n,
                    "test_incident_duplicates": sum(1 for t in normal if t["incident_id"]),
                    "test_adversarial": len(adversarial), "kb_articles": len(eng.kb),
                    "categories": len(eng.taxonomy["categories"]),
                    "subcategories": sum(len(v) for v in eng.taxonomy["categories"].values())},
        "classification": cls, "retrieval": retrieval, "duplicate_labels": dup_label, "resolution": resolution,
        "fallback": fallback, "traceability": traceability, "mttr": mttr,
        "latency_ms": {"mean": round(sum(lat) / len(lat), 1), "p95": round(sorted(lat)[int(0.95 * len(lat))], 1)},
        "errors": {"classification": errors_cls[:10], "retrieval_top1_wrong": errors_ret[:10]},
        "runtime_s": round(time.time() - t0, 1),
    }
    C.REPORTS_DIR.mkdir(exist_ok=True)
    (C.REPORTS_DIR / "eval_results.json").write_text(json.dumps(out, indent=2))
    write_markdown(out)
    print(json.dumps({k: out[k] for k in ("classification", "retrieval", "resolution", "mttr", "latency_ms")}, indent=1)[:4000])
    print("fallback:", {k: v for k, v in fallback.items() if k != "adversarial_detail"})
    print("dup labels:", dup_label, "trace:", traceability)


def write_markdown(o):
    c, r, res, f, m = o["classification"], o["retrieval"], o["resolution"], o["fallback"], o["mttr"]
    d = o["dataset"]
    L = []
    L.append("# Evaluation Report – Intelligent IT Ticket Analysis & Resolution Assistant\n")
    L.append("_Auto-generated by `scripts/evaluate.py`. All data is **synthetic**; labels are generated by construction "
             "(see `data/generate_data.py`), not by human annotators._\n")
    L.append("## 1. Dataset\n")
    L.append(f"| Item | Value |\n|---|---|\n| Historical tickets (retrieval corpus + classifier training) | {d['historical_tickets']} |\n"
             f"| Held-out test tickets | {d['test_tickets']} ({d['test_normal']} labelled normal, {d['test_adversarial']} adversarial) |\n"
             f"| Test tickets that belong to a live incident cluster (true duplicates) | {d['test_incident_duplicates']} |\n"
             f"| Approved KB articles | {d['kb_articles']} |\n| Taxonomy | {d['categories']} categories, {d['subcategories']} subcategories, P1–P4 |\n")
    L.append("Historical tickets carry realistic noise: ~12% low-quality closure notes (\"fixed\"), ~11% open/cancelled, "
             "PII in free text (redacted at ingestion), confidential HR/Payroll tickets, and deliberate *keyword traps* "
             "(e.g. 'password' appears in Password Reset, Account Lockout and Outlook prompt tickets; 'certificate' in WiFi, SSO and SSL tickets).\n")
    L.append("## 2. Method\n")
    L.append("- **Classification**: accuracy and macro-F1 against generated labels; priority recall per class and the "
             "rate at which true P1/P2 tickets are under-prioritised (the operationally costly error).\n"
             "- **Retrieval**: a historical ticket is *relevant* if it shares the test ticket's root cause. P@5, MRR, nDCG@5. "
             "*Duplicate hit@3*: for tickets from an incident cluster, is a sibling from the same incident in the top 3. "
             "Hybrid retrieval is compared with pure keyword baselines (BM25, TF-IDF) and pure semantic (LSA).\n"
             "- **Resolution usefulness (proxy for analyst review)**: the top path is *correct* if the majority root cause of its "
             "supporting tickets equals the true root cause. Real analyst judgement is captured in the app via FR-06 feedback.\n"
             "- **Confidence & fallback**: adversarial tickets (vague, gibberish, out-of-scope, multi-issue) must come back LOW "
             "(escalate/clarify); we also measure false escalations and *confidently wrong* (HIGH but wrong) answers.\n"
             "- **MTTR**: replay simulation (assumptions below) + live capture of created/recommended/resolved timestamps in the app.\n")
    L.append("## 3. Results\n### 3.1 Classification (FR-01)\n")
    L.append("| Target | Accuracy | Macro-F1 |\n|---|---|---|")
    for k in ("category", "subcategory", "priority"):
        L.append(f"| {k} | {c[k]['accuracy']} | {c[k]['macro_f1']} |")
    L.append(f"\nPriority recall per class: {c['priority']['per_class_recall']}. "
             f"True P1/P2 predicted as P3/P4: **{c['priority']['under_prioritised_rate_P1_P2']}**.\n")
    if c["top_subcategory_confusions"]:
        L.append("Most frequent subcategory confusions:\n\n| True | Predicted | Count |\n|---|---|---|")
        for x in c["top_subcategory_confusions"]:
            L.append(f"| {x['true']} | {x['pred']} | {x['count']} |")
    L.append("\n### 3.2 Similar / duplicate retrieval (FR-02)\n")
    L.append("| Mode | P@5 | MRR | nDCG@5 | Duplicate hit@3 |\n|---|---|---|---|---|")
    for k, v in r.items():
        L.append(f"| {'**hybrid (ours)**' if k == 'hybrid' else k} | {v['precision_at_5']} | {v['mrr']} | {v['ndcg_at_5']} | {v['duplicate_hit_at_3']} |")
    hb, bm = r["hybrid"], r["bm25"]
    L.append(f"\n**Interpretation.** BM25 is a strong keyword baseline on this data (P@5 {bm['precision_at_5']}); hybrid is "
             f"on par for root-cause retrieval (P@5 {hb['precision_at_5']}) but finds the *live-incident sibling* more often "
             f"(duplicate hit@3 {hb['duplicate_hit_at_3']} vs {bm['duplicate_hit_at_3']}) because it uses service/time metadata, "
             "and - unlike BM25, whose scores are only comparable within one query - it produces an *absolute* 0-1 score that "
             "the duplicate labels, evidence threshold and confidence gate depend on. Pure TF-IDF or pure LSA are clearly worse.")
    dl = o["duplicate_labels"]
    L.append(f"\nMatches labelled DUPLICATE: {dl['labelled_duplicate']}; of these {dl['same_incident']} are from the same incident "
             f"and {dl['same_root_cause']} share the root cause.\n")
    L.append("### 3.3 Resolution recommendation (FR-03/04)\n")
    L.append(f"| Metric | Value |\n|---|---|\n| Top-1 path correct | {res['top1_path_correct']} |\n| Correct path in top 3 | {res['top3_path_contains_correct']} |\n"
             f"| Top-1 linked KB article correct | {res['top1_kb_link_correct']} |\n| Tickets with at least one path | {res['tickets_with_a_path']} |\n")
    L.append("Top-1 correctness by confidence level (calibration check):\n\n| Level | Correct rate | n |\n|---|---|---|")
    for k, v in res["top1_correct_by_confidence_level"].items():
        L.append(f"| {k} | {v['correct_rate']} | {v['n']} |")
    L.append("\n### 3.4 Confidence & fallback (FR-05)\n")
    L.append(f"- Adversarial tickets flagged LOW: **{f['adversarial_flagged']}/{f['adversarial_total']}**\n"
             f"- Normal tickets by level: {f['normal_level_distribution']} (false escalation rate {f['false_escalation_rate']})\n"
             f"- Confidently wrong (HIGH but wrong top path): {f['confidently_wrong_rate']}\n")
    L.append("| Adversarial ticket | Type | Level | Action | Flags |\n|---|---|---|---|---|")
    for a in f["adversarial_detail"]:
        L.append(f"| {a['title']} | {a['type']} | {a['level']} | {a['action']} | {', '.join(a['flags'])} |")
    t = o["traceability"]
    L.append(f"\n### 3.5 Traceability (FR-04/08)\n\n- Paths whose evidence all carry a source id: {t['paths_with_source_ids']}\n"
             f"- Evidence items with a human-readable reason: {t['evidence_items_with_reason']}\n"
             f"- Classifications with explanation terms: {t['classifications_with_explanation_terms']}\n")
    L.append(f"### 3.6 MTTR (FR-09)\n\n| | Hours |\n|---|---|\n| Manual baseline MTTR | {m['baseline_mttr_hours']} |\n"
             f"| Assisted MTTR | {m['assisted_mttr_hours']} |\n| Reduction | **{m['reduction_pct']}%** |\n\n{m['method']}\n\nSensitivity to the diagnosis-share assumption:\n")
    L.append("| Assumption | Baseline | Assisted | Reduction % |\n|---|---|---|---|")
    for k, v in m["sensitivity"].items():
        L.append(f"| {k} | {v['baseline']} | {v['assisted']} | {v['reduction_pct']} |")
    L.append(f"\nLatency per analysis: mean {o['latency_ms']['mean']} ms, p95 {o['latency_ms']['p95']} ms (CPU only).\n")
    L.append("## 4. Observed errors\n")
    if o["errors"]["classification"]:
        L.append("Sample classification errors:\n\n| Ticket | Title | True | Predicted | p |\n|---|---|---|---|---|")
        for e in o["errors"]["classification"][:6]:
            L.append(f"| {e['ticket']} | {e['title']} | {e['true']} | {e['pred']} | {e['p']} |")
    if o["errors"]["retrieval_top1_wrong"]:
        L.append("\nSample retrieval misses (top-1 from a different root cause):\n\n| Ticket | Title | Top-1 match | Score |\n|---|---|---|---|")
        for e in o["errors"]["retrieval_top1_wrong"][:6]:
            L.append(f"| {e['ticket']} | {e['title']} | {e['top1']} – {e['top1_title']} ({e['top1_rc']} vs {e['true_rc']}) | {e['score']} |")
    L.append("""
The one adversarial ticket not flagged LOW ("Everything slow" - five issues in one ticket) was routed MEDIUM /
review: each symptom is individually well known, so evidence looked consistent. A multi-issue detector (count of distinct
symptom clusters) is the planned fix.

Patterns: most errors are between root causes that share a subcategory and vocabulary (e.g. *VPN client outdated*
vs *VPN gateway capacity*; *DB blocking* vs *app-server memory leak*), where only impact scope or a specific error
string differs. Priority is the weakest target: it is set by an explicit ITIL impact x urgency policy (`app/priority.py`) when the
ticket states its impact, and by the ML model otherwise; misspelt impact phrases ("custoemrs are impacted") and tickets
that state no impact cause most misses. Priority is shown with its rationale so the analyst can override it.

## 5. Known limitations
- **Synthetic data**: generated from templates, so absolute scores are optimistic versus real ITSM data; the *relative*
  comparison (hybrid vs keyword) and the fallback behaviour are the meaningful results.
- **Resolution usefulness** is measured by a root-cause proxy, not real analyst review. The UI captures real
  useful/incorrect/unresolved feedback (FR-06) for a pilot.
- **MTTR reduction is simulated** with stated assumptions; live timestamps are captured per analysis for a real baseline comparison.
- LSA is a light-weight semantic model chosen to run offline on CPU; a sentence-embedding model (e.g. bge/e5) is a drop-in
  replacement in `app/retriever.py` for better paraphrase handling.
- Feedback re-weighting is a simple per-ticket multiplier; it is not yet used to retrain the classifier.
- RBAC is a demo header (`X-Role`); production would integrate with SSO groups and the ITSM ACLs.
""")
    (C.REPORTS_DIR / "EVALUATION.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
