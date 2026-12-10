"""FR-05 Confidence scoring and fallback (clarify / escalate)."""
from . import config as C

CLARIFY_QUESTIONS = [
    "Which application or service is affected?",
    "What exact error message or code do you see?",
    "When did it start, and did anything change (update, password change, new device)?",
    "How many users are affected, and is there a workaround?",
]


def assess(cls: dict, matches: list, recs: dict, n_informative: int, kb_hits: list) -> dict:
    reasons, flags = [], []
    top = matches[0]["score"] if matches else 0.0
    c_cls = cls["subcategory_confidence"]
    c_ret = min(1.0, top / 0.75)
    paths = recs["paths"]
    c_agree = paths[0]["support_share"] if paths and paths[0]["support_count"] else 0.0
    top5 = matches[:5]
    consistency = (sum(1 for m in top5 if m["subcategory"] == cls["subcategory"]) / len(top5)) if top5 else 0.0

    score = 0.30 * c_cls + 0.30 * c_ret + 0.20 * c_agree + 0.20 * consistency
    action = None

    if n_informative < C.MIN_INFORMATIVE_TOKENS:
        flags.append("INSUFFICIENT_DETAIL")
        reasons.append(f"only {n_informative} recognisable technical terms in the ticket")
        score = min(score, 0.3)
        action = "CLARIFY"
    if top < C.MIN_EVIDENCE_SCORE:
        flags.append("NO_SUPPORTING_EVIDENCE")
        reasons.append(f"best historical match is weak (similarity {top:.2f})")
        score = min(score, 0.35)
    alt = cls["alternatives"][0] if cls["alternatives"] else None
    cat_dist = cls.get("category_distribution", [])
    if len(cat_dist) > 1 and cat_dist[1]["p"] >= 0.25 and cat_dist[0]["p"] - cat_dist[1]["p"] < 0.25:
        flags.append("CONFLICTING_SIGNALS")
        reasons.append(f"ticket fits both '{cat_dist[0]['category']}' ({cat_dist[0]['p']:.2f}) and "
                       f"'{cat_dist[1]['category']}' ({cat_dist[1]['p']:.2f}) - may contain multiple issues")
        score = min(score, 0.45)
    if top5 and consistency < 0.4:
        flags.append("EVIDENCE_DISAGREES_WITH_CLASSIFICATION")
        reasons.append(f"only {int(consistency * len(top5))}/{len(top5)} top matches share the predicted subcategory")
    if not paths:
        flags.append("NO_RESOLUTION_PATH")
        reasons.append("no resolved ticket or approved KB article supports a fix")
        score = min(score, 0.35)
    if c_cls < 0.35:
        reasons.append(f"classifier unsure (subcategory p={c_cls:.2f})")

    if score >= C.HIGH_CONF:
        level = "HIGH"
    elif score >= C.MEDIUM_CONF:
        level = "MEDIUM"
    else:
        level = "LOW"
    if action is None:
        action = {"HIGH": "RECOMMEND", "MEDIUM": "RECOMMEND_WITH_REVIEW", "LOW": "ESCALATE"}[level]
    if level == "HIGH":
        reasons.insert(0, "strong, consistent evidence from similar resolved tickets")

    ticket_backed = [p for p in paths if p["support_count"]]
    group = ticket_backed[0]["assignment_group"] if ticket_backed else None
    if action == "CLARIFY":
        route = "Service-Desk-L1 (return to requester for details, then re-analyse)"
    else:
        route = f"{group or 'Service-Desk-L2'} (human review)"
    return {
        "level": level, "score": round(score, 3), "action": action, "flags": flags, "reasons": reasons,
        "components": {"classification": round(c_cls, 3), "retrieval": round(c_ret, 3),
                       "resolution_agreement": round(c_agree, 3), "evidence_consistency": round(consistency, 3)},
        "clarifying_questions": CLARIFY_QUESTIONS if action in ("CLARIFY", "ESCALATE") else [],
        "escalation": None if level != "LOW" else {
            "route_to": route,
            "note": "Recommendation withheld as unsupported. Analyst must triage manually; "
                    "any partial evidence below is for reference only.",
        },
    }
