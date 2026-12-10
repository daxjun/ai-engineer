"""RAG module: summaries, cited recommendations, confidence gate (FR-03/04/05). Owner: RAG member.

Public surface (the contract in core/interfaces.py):
    summarizer.summarize(title, description) -> Summary
    recommender.recommend(title, description, similar, kbs, role) -> RecommendationResult
    confidence.signals(cls, similar, llm_category, th) -> dict
    confidence.gate(signals, th, text) -> GateResult

Inputs come from classification (ClassificationResult) and retrieval
(SimilarTicketResult, KBResult). Work on this module alone with the samples in
core/fixtures/:  python -m rag
"""
