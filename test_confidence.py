
from app.confidence import (
    assess_confidence,
    calculate_resolution_agreement,
)


# Temporary test thresholds.
# Replace these with the official values from the project configuration.
THRESHOLDS = {
    "high_cat_prob": 0.85,
    "medium_cat_prob": 0.65,
    "high_rerank_score": 0.80,
    "medium_rerank_score": 0.60,
    "high_agreement": 1.0,
    "medium_agreement": 2 / 3,
}


def test_agreement():
    resolutions = [
        "Restart server",
        "Restart server",
        "Check network",
    ]

    result = calculate_resolution_agreement(resolutions)

    assert abs(result - (2 / 3)) < 0.001


def test_high_confidence():
    result = assess_confidence(
        priority="P3",
        classifier_probability=0.95,
        top1_rerank_score=0.90,
        top3_resolutions=[
            "Restart server",
            "Restart server",
            "Restart server",
        ],
        thresholds=THRESHOLDS,
    )

    assert result["confidence"] == "High"
    assert result["requires_human_review"] is False


def test_medium_confidence():
    result = assess_confidence(
        priority="P3",
        classifier_probability=0.75,
        top1_rerank_score=0.70,
        top3_resolutions=[
            "Restart server",
            "Restart server",
            "Check network",
        ],
        thresholds=THRESHOLDS,
    )

    assert result["confidence"] == "Medium"
    assert result["requires_human_review"] is True


def test_low_confidence():
    result = assess_confidence(
        priority="P3",
        classifier_probability=0.40,
        top1_rerank_score=0.45,
        top3_resolutions=[
            "Restart server",
            "Check network",
            "Reinstall application",
        ],
        thresholds=THRESHOLDS,
    )

    assert result["confidence"] == "Low"
    assert result["requires_human_review"] is True


def test_p1_override():
    result = assess_confidence(
        priority="P1",
        classifier_probability=0.99,
        top1_rerank_score=0.99,
        top3_resolutions=[
            "Restart server",
            "Restart server",
            "Restart server",
        ],
        thresholds=THRESHOLDS,
    )

    assert result["confidence"] == "High"
    assert result["requires_human_review"] is True
    assert "P1" in result["reason"]


def test_missing_signal():
    result = assess_confidence(
        priority="P3",
        classifier_probability=None,
        top1_rerank_score=0.90,
        top3_resolutions=["Restart server"],
        thresholds=THRESHOLDS,
    )

    assert result["confidence"] == "Low"
    assert result["requires_human_review"] is True


if __name__ == "__main__":
    test_agreement()
    test_high_confidence()
    test_medium_confidence()
    test_low_confidence()
    test_p1_override()
    test_missing_signal()

    print("All confidence tests passed!")
