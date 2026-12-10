
"""
Offline evaluation for fallback and confidence-gate behavior.

Run:
    py eval/eval_fallback.py
"""

import sys
from pathlib import Path

# Ensure project root is importable when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.confidence import assess_confidence
from app.recommender import recommend


THRESHOLDS = {
    "high_cat_prob": 0.85,
    "medium_cat_prob": 0.65,
    "high_rerank_score": 0.80,
    "medium_rerank_score": 0.60,
    "high_agreement": 1.0,
    "medium_agreement": 2 / 3,
}


TEST_CASES = [
    {
        "name": "Vague ticket",
        "priority": "P3",
        "classifier_probability": 0.45,
        "top1_rerank_score": 0.40,
        "top3_resolutions": [
            "network issue",
            "printer issue",
            "account issue",
        ],
        "expected_confidence": "Low",
        "expected_review": True,
    },
    {
        "name": "Conflicting resolutions",
        "priority": "P2",
        "classifier_probability": 0.75,
        "top1_rerank_score": 0.70,
        "top3_resolutions": [
            "reset password",
            "restart network",
            "reset password",
        ],
        "expected_confidence": "Medium",
        "expected_review": True,
    },
    {
        "name": "Strong matching signals",
        "priority": "P3",
        "classifier_probability": 0.95,
        "top1_rerank_score": 0.92,
        "top3_resolutions": [
            "reset password",
            "reset password",
            "reset password",
        ],
        "expected_confidence": "High",
        "expected_review": False,
    },
    {
        "name": "P1 mandatory review",
        "priority": "P1",
        "classifier_probability": 0.98,
        "top1_rerank_score": 0.95,
        "top3_resolutions": [
            "server outage",
            "server outage",
            "server outage",
        ],
        "expected_confidence": "High",
        "expected_review": True,
    },
    {
        "name": "Missing confidence signals",
        "priority": "P3",
        "classifier_probability": None,
        "top1_rerank_score": None,
        "top3_resolutions": [],
        "expected_confidence": "Low",
        "expected_review": True,
    },
]


def evaluate_confidence():
    print("\nCONFIDENCE GATE EVALUATION")
    print("-" * 65)

    passed = 0

    for case in TEST_CASES:
        result = assess_confidence(
            priority=case["priority"],
            classifier_probability=case["classifier_probability"],
            top1_rerank_score=case["top1_rerank_score"],
            top3_resolutions=case["top3_resolutions"],
            thresholds=THRESHOLDS,
        )

        confidence_ok = (
            result["confidence"] == case["expected_confidence"]
        )
        review_ok = (
            result["requires_human_review"] == case["expected_review"]
        )

        success = confidence_ok and review_ok

        if success:
            passed += 1

        print(
            f"{'PASS' if success else 'FAIL'} | "
            f"{case['name']} | "
            f"Confidence: {result['confidence']} | "
            f"Human review: {result['requires_human_review']}"
        )

    print(f"\nConfidence tests: {passed}/{len(TEST_CASES)} passed")
    return passed, len(TEST_CASES)


def evaluate_empty_evidence_fallback():
    print("\nRECOMMENDER FALLBACK EVALUATION")
    print("-" * 65)

    cases = [
        {
            "name": "Vague ticket with no evidence",
            "ticket": {
                "description": "Something is not working. Please help."
            },
        },
        {
            "name": "General ticket with no evidence",
            "ticket": {
                "description": "I am facing an issue with my system."
            },
        },
        {
            "name": "Specific ticket with no evidence",
            "ticket": {
                "description": "Unable to connect to the company VPN."
            },
        },
    ]

    passed = 0

    for case in cases:
        result = recommend(
            ticket=case["ticket"],
            retrieved_documents=[],
        )

        is_fallback = result.get("fallback") is True

        if is_fallback:
            passed += 1

        print(
            f"{'PASS' if is_fallback else 'FAIL'} | "
            f"{case['name']} | "
            f"Fallback: {result.get('fallback')}"
        )

    print(f"\nFallback tests: {passed}/{len(cases)} passed")
    return passed, len(cases)


def main():
    confidence_passed, confidence_total = evaluate_confidence()
    fallback_passed, fallback_total = evaluate_empty_evidence_fallback()

    total_passed = confidence_passed + fallback_passed
    total_tests = confidence_total + fallback_total

    print("\n" + "=" * 65)
    print(f"TOTAL: {total_passed}/{total_tests} tests passed")
    print("=" * 65)

    if total_passed != total_tests:
        sys.exit(1)


if __name__ == "__main__":
    main()
