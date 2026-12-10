
from app.recommender import (
    recommend,
    _validate_citations,
    _prepare_evidence,
)


def test_no_evidence():
    result = recommend("Production server is down", [])

    assert result["fallback"] is True
    assert "No relevant" in result["recommendation"]


def test_prepare_evidence():
    documents = [
        {
            "id": "KB-01",
            "title": "Server troubleshooting",
            "content": "Check server connectivity.",
        }
    ]

    evidence = _prepare_evidence(documents)

    assert len(evidence) == 1
    assert evidence[0]["id"] == "KB-01"


def test_valid_citation():
    evidence = [
        {
            "id": "KB-01",
            "title": "Server troubleshooting",
            "content": "Check server connectivity.",
        }
    ]

    valid, invalid = _validate_citations(
        "Check connectivity [KB-01].",
        evidence,
    )

    assert valid is True
    assert invalid == []


def test_invalid_citation():
    evidence = [
        {
            "id": "KB-01",
            "title": "Server troubleshooting",
            "content": "Check server connectivity.",
        }
    ]

    valid, invalid = _validate_citations(
        "Restart server [KB-999].",
        evidence,
    )

    assert valid is False
    assert "KB-999" in invalid


def test_missing_citation():
    evidence = [
        {
            "id": "KB-01",
            "title": "Server troubleshooting",
            "content": "Check server connectivity.",
        }
    ]

    valid, invalid = _validate_citations(
        "Check server connectivity.",
        evidence,
    )

    assert valid is False
    assert invalid == []


if __name__ == "__main__":
    test_no_evidence()
    test_prepare_evidence()
    test_valid_citation()
    test_invalid_citation()
    test_missing_citation()

    print("All recommender tests passed!")
