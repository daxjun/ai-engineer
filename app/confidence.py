
from collections import Counter
from typing import Any


def calculate_resolution_agreement(
    top3_resolutions: list[str],
) -> float:
    """Return the proportion of top-3 resolutions agreeing."""

    valid = [
        str(item).strip().lower()
        for item in (top3_resolutions or [])
        if item and str(item).strip()
    ]

    if not valid:
        return 0.0

    counts = Counter(valid)
    return counts.most_common(1)[0][1] / len(valid)


def _validate_thresholds(thresholds: dict[str, float]) -> None:
    required = [
        "high_cat_prob",
        "medium_cat_prob",
        "high_rerank_score",
        "medium_rerank_score",
        "high_agreement",
        "medium_agreement",
    ]

    missing = [key for key in required if key not in thresholds]
    if missing:
        raise ValueError(f"Missing confidence thresholds: {missing}")

    for key in required:
        if not 0 <= thresholds[key] <= 1:
            raise ValueError(f"{key} must be between 0 and 1")

    pairs = [
        ("high_cat_prob", "medium_cat_prob"),
        ("high_rerank_score", "medium_rerank_score"),
        ("high_agreement", "medium_agreement"),
    ]

    for high, medium in pairs:
        if thresholds[high] < thresholds[medium]:
            raise ValueError(f"{high} must be >= {medium}")


def assess_confidence(
    priority: str,
    classifier_probability: float | None,
    top1_rerank_score: float | None,
    top3_resolutions: list[str] | None,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """
    Assess confidence using classifier probability,
    top-1 reranker score, and top-3 resolution agreement.

    P1 tickets always require human review.
    """

    _validate_thresholds(thresholds)

    agreement = calculate_resolution_agreement(
        top3_resolutions or []
    )

    signals = {
        "classifier_probability": classifier_probability,
        "top1_rerank_score": top1_rerank_score,
        "resolution_agreement": agreement,
    }

    missing = (
        classifier_probability is None
        or top1_rerank_score is None
        or not top3_resolutions
    )

    if missing:
        confidence = "Low"
        reason = "One or more confidence signals are missing."

    elif (
        classifier_probability >= thresholds["high_cat_prob"]
        and top1_rerank_score >= thresholds["high_rerank_score"]
        and agreement >= thresholds["high_agreement"]
    ):
        confidence = "High"
        reason = "All three confidence signals meet high thresholds."

    elif (
        classifier_probability >= thresholds["medium_cat_prob"]
        and top1_rerank_score >= thresholds["medium_rerank_score"]
        and agreement >= thresholds["medium_agreement"]
    ):
        confidence = "Medium"
        reason = "All three confidence signals meet medium thresholds."

    else:
        confidence = "Low"
        reason = "One or more confidence signals are below medium thresholds."

    is_p1 = str(priority).strip().upper() == "P1"
    requires_human_review = is_p1 or confidence != "High"

    if is_p1:
        reason = "P1 priority: human review is mandatory."

    return {
        "confidence": confidence,
        "requires_human_review": requires_human_review,
        "reason": reason,
        "signals": signals,
        "escalation_message": (
            "Human review required."
            if requires_human_review
            else "High confidence: eligible for automated recommendation."
        ),
    }
