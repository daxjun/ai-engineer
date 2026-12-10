"""Classification module tests. Run alone: python -m pytest classification"""
import pytest

from classification import ticket_text
from core import config
from core.interfaces import check_classification
from core.samples import scenarios


def test_ticket_text_redacts_and_drops_placeholders():
    t = ticket_text("VPN down", "call me on +91 98765 43210, mail priya.iyer@contoso.com")
    assert "98765" not in t and "contoso" not in t
    assert "[PHONE]" not in t and "[EMAIL]" not in t


@pytest.mark.skipif(not config.MODELS_PKL.exists(), reason="run `python run.py train` first")
def test_predict_matches_contract_and_fixtures():
    from classification import TicketClassifier

    clf = TicketClassifier.load()
    texts = [f"{s['ticket']['title']}\n{s['ticket']['description']}" for s in scenarios().values()]
    out = clf.predict(texts)
    assert check_classification(out) == []
    expected = {name: s["classification"]["category"]["label"] for name, s in scenarios().items()}
    assert {n: o["category"]["label"] for n, o in zip(scenarios(), out)} == expected


@pytest.mark.skipif(not config.MODELS_PKL.exists(), reason="run `python run.py train` first")
def test_placeholders_do_not_change_the_prediction():
    from classification import TicketClassifier

    clf = TicketClassifier.load()
    a, b = clf.predict(["Outlook disconnected\nno new mail since lunch",
                        "Outlook disconnected\nno new mail since lunch [PHONE] [EMAIL]"])
    assert a["category"] == b["category"]
