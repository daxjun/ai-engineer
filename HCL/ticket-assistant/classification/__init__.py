"""Classification module (FR-01). Owner: classification member.

Public surface (the contract in core/interfaces.py):
    TicketClassifier.train(train, val) / .load() / .save()
    clf.predict([text, ...]) -> list[ClassificationResult]
    ticket_text(title, description) -> the redacted text the model sees
"""
from classification.model import FIELDS, TicketClassifier, ticket_text

__all__ = ["TicketClassifier", "ticket_text", "FIELDS"]
