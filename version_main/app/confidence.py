"""FR-05 confidence gate. Owner: D.

Rules over three signals: classifier probability, top-1 rerank score, and
agreement among the top-3 resolutions. Confidence never comes from the LLM's
own claim of certainty. P1 tickets always require human review.

    High:   category prob >= high_cat_prob, top-1 >= high_top1, >= 2 of top 3 share a resolution
    Low:    category prob < low_cat_prob, or top-1 < low_top1, or the second opinion disagrees
    Medium: anything else ("verify before applying")

The second opinion is the LLM's category when the LLM answered, otherwise the
category shared by at least 2 of the top 3 retrieved tickets.

    python -m app.confidence   # tune thresholds on the validation split
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Optional

import numpy as np

from app import config
from app.retriever import extract_error_codes, mentions_environment, mentions_scope

L2_GROUP = {
    "Access": "L2 Identity",
    "Application": "L2 Application Support",
    "Network": "L2 Network",
    "Email & Collaboration": "L2 Messaging",
    "Hardware": "L2 Desktop Support",
    "Infrastructure & Config": "L2 Platform",
    "General / Service request": "Service Desk (triage)",
}


def family(s: dict) -> str:
    return s.get("kb_id") or s.get("duplicate_group_id") or s["id"]


def retrieval_opinion(similar: list[dict], min_score: float) -> Optional[str]:
    top = [s for s in similar[:3] if s["score"] >= min_score]
    if len(top) < 2:
        return None
    cat, n = Counter(s["category"] for s in top).most_common(1)[0]
    return cat if n >= 2 else None


def signals(cls: dict, similar: list[dict], llm_category: Optional[str], th: dict) -> dict:
    top3 = similar[:3]
    fams = Counter(family(s) for s in top3)
    second = llm_category or retrieval_opinion(similar, th["low_top1"])
    return {
        "cat_prob": float(cls["category"]["confidence"]),
        "top1": float(similar[0]["score"]) if similar else 0.0,
        "agree": int(max(fams.values())) if fams else 0,
        "second_opinion": second,
        "second_opinion_source": "llm" if llm_category else ("retrieval" if second else None),
        "disagree": bool(second and second != cls["category"]["label"]),
        "priority": cls["priority"]["label"],
        "category": cls["category"]["label"],
        "subcategory": cls["subcategory"]["label"],
    }


def level_for(sig: dict, th: dict) -> tuple[str, list[str]]:
    reasons = []
    if sig["cat_prob"] < th["low_cat_prob"]:
        reasons.append(f"category probability {sig['cat_prob']:.2f} < {th['low_cat_prob']:.2f}")
    if sig["top1"] < th["low_top1"]:
        reasons.append(f"best match score {sig['top1']:.2f} < {th['low_top1']:.2f}")
    if sig["disagree"]:
        reasons.append(f"{sig['second_opinion_source']} second opinion says {sig['second_opinion']}")
    # Addition to the design's rules: the classifier has a label for tickets too vague to act on.
    if sig.get("subcategory") == "Needs triage":
        reasons.append("classified as too vague to act on (Needs triage)")
    if reasons:
        return "Low", reasons
    if (sig["cat_prob"] >= th["high_cat_prob"] and sig["top1"] >= th["high_top1"]
            and sig["agree"] >= th["high_agree"]):
        return "High", [f"category {sig['cat_prob']:.2f}, best match {sig['top1']:.2f}, "
                        f"{sig['agree']} of top 3 share a fix"]
    why = []
    if sig["cat_prob"] < th["high_cat_prob"]:
        why.append(f"category probability {sig['cat_prob']:.2f}")
    if sig["top1"] < th["high_top1"]:
        why.append(f"best match {sig['top1']:.2f}")
    if sig["agree"] < th["high_agree"]:
        why.append(f"only {sig['agree']} of top 3 share a fix")
    return "Medium", why or ["between thresholds"]


def missing_details(text: str) -> list[str]:
    ask = []
    if not extract_error_codes(text):
        ask.append("error code")
    if not mentions_scope(text):
        ask.append("affected users")
    if not mentions_environment(text):
        ask.append("environment")
    return ask or ["screenshot of the error", "steps already tried"]


def gate(sig: dict, th: dict, text: str) -> dict:
    level, reasons = level_for(sig, th)
    out = {"level": level, "reasons": reasons, "fallback": None, "banner": None,
           "human_review_required": sig["priority"] == "P1"}
    if level == "Low":
        to = L2_GROUP.get(sig["category"], "L2 Service Desk")
        ask = missing_details(text)
        out["fallback"] = {"action": "escalate", "to": to, "ask_for": ask,
                           "message": f"Escalate to {to}. Ask the user for: {', '.join(ask)}."}
        out["banner"] = "Low confidence: escalate to L2 and collect the missing details."
    elif level == "Medium":
        out["banner"] = "Verify before applying."
    if out["human_review_required"]:
        out["banner"] = "P1: human review required. " + (out["banner"] or "")
    return out


# ------------------------------------------------------------------ tuning
def tune(records: list[dict], th: dict) -> dict:
    """records: [{sig, kind, top1_correct}] from the validation split.

    Low thresholds maximise (escalation rate on tickets with no true duplicate in the
    index: general requests and hard negatives) - (false escalation on normal tickets
    whose top match is correct). The grid stays near the design's starting values and
    ties go to the values closest to them, because the validation set is small.
    High thresholds maximise High coverage subject to >= 95% of High tickets having a
    correct top-1 match, counting every ticket kind.
    """
    normal = [r for r in records if r["kind"] == "variant"]
    no_dup = [r for r in records if r["kind"] in ("general", "hard_negative")]
    th = dict(th)
    d_lc, d_lt = config.DEFAULT_THRESHOLDS["low_cat_prob"], config.DEFAULT_THRESHOLDS["low_top1"]

    def low(r, lc, lt):
        s = r["sig"]
        return s["cat_prob"] < lc or s["top1"] < lt or s["disagree"] or s.get("subcategory") == "Needs triage"

    best = None
    for lc in np.arange(0.35, 0.601, 0.05):
        for lt in np.arange(0.20, 0.801, 0.05):
            esc = np.mean([low(r, lc, lt) for r in no_dup]) if no_dup else 0.0
            false_esc = np.mean([low(r, lc, lt) for r in normal if r["top1_correct"]]) if normal else 0.0
            j = esc - false_esc
            key = (round(j, 4), -round(abs(lc - d_lc) + abs(lt - d_lt), 4))
            if best is None or key > best[0]:
                best = (key, float(round(lc, 2)), float(round(lt, 2)), esc, false_esc)
    th["low_cat_prob"], th["low_top1"] = best[1], best[2]

    d_hc, d_ht = config.DEFAULT_THRESHOLDS["high_cat_prob"], config.DEFAULT_THRESHOLDS["high_top1"]
    best_h = None
    for hc in np.arange(0.50, 0.951, 0.05):
        for ht in np.arange(0.40, 0.951, 0.05):
            sel = [r for r in records if not low(r, th["low_cat_prob"], th["low_top1"])
                   and r["sig"]["cat_prob"] >= hc and r["sig"]["top1"] >= ht and r["sig"]["agree"] >= th["high_agree"]]
            if not sel:
                continue
            prec = float(np.mean([r["top1_correct"] for r in sel]))
            cov = len(sel) / max(1, len(normal))
            if prec >= 0.95:
                key = (round(cov, 4), -round(abs(hc - d_hc) + abs(ht - d_ht), 4))
                if best_h is None or key > best_h[0]:
                    best_h = (key, float(round(hc, 2)), float(round(ht, 2)), prec, cov)
    if best_h:
        th["high_cat_prob"], th["high_top1"] = best_h[1], best_h[2]
    # High can never sit below the Low cut-offs; store the effective values.
    th["high_cat_prob"] = max(th["high_cat_prob"], th["low_cat_prob"])
    th["high_top1"] = max(th["high_top1"], th["low_top1"])
    th["_tuning"] = {
        "val_no_duplicate_escalation": round(float(best[3]), 3),
        "val_false_escalation": round(float(best[4]), 3),
        "val_high_precision": round(best_h[3], 3) if best_h else None,
        "val_high_coverage_of_normal": round(best_h[4], 3) if best_h else None,
        "n_normal": len(normal), "n_no_duplicate": len(no_dup),
    }
    return th


def main() -> None:
    from app.pipeline import Resources, analyze_dict
    from app.retriever import Retriever, load_reranker

    train = json.loads((config.SPLITS / "train.json").read_text())
    val = json.loads((config.SPLITS / "val.json").read_text())
    labels = {l["ticket_id"]: l for l in json.loads(config.LABELS_JSON.read_text())}
    th = config.load_thresholds()
    res = Resources.load()
    r_train = Retriever.build(train)  # val queries must not see val tickets
    r_train.reranker = load_reranker()
    res.retriever = r_train
    records = []
    for t in val:
        a = analyze_dict({"title": t["title"], "description": t["description"]}, res, th=th)
        top = a["similar_tickets_raw"][0] if a["similar_tickets_raw"] else None
        records.append({
            "sig": a["signals"], "kind": labels[t["ticket_id"]]["kind"],
            "top1_correct": bool(top and t.get("duplicate_group_id")
                                 and top.get("duplicate_group_id") == t["duplicate_group_id"]),
        })
    new = tune(records, th)
    print(f"tuned on {len(records)} validation tickets: " + json.dumps(new["_tuning"]))
    for k in ("high_cat_prob", "high_top1", "low_cat_prob", "low_top1"):
        print(f"  {k:14s} {th[k]:.2f} -> {new[k]:.2f}")
    config.THRESHOLDS_JSON.write_text(json.dumps(new, indent=2))


if __name__ == "__main__":
    main()
