"""Retrieval module: hybrid search, duplicate detection, KB search. Owner: retrieval member.

Public surface (the contract in core/interfaces.py):
    Retriever.build(docs) / Retriever.load() / r.save()
    r.query_info(title, description, ...) -> QueryInfo
    r.search(q, filters=None, k=5) -> list[SimilarTicketResult]
    r.search_kb(q, similar) -> list[KBResult]
    load_reranker(), load_kb()
"""
from retrieval.encoders import Encoder
from retrieval.index import Candidate, QueryInfo, Retriever, doc_text, load_kb, tokenize
from retrieval.rerankers import FEATURES, CrossEncoderReranker, FeatureReranker, load_reranker

__all__ = ["Retriever", "QueryInfo", "Candidate", "Encoder", "FeatureReranker", "CrossEncoderReranker",
           "load_reranker", "load_kb", "tokenize", "doc_text", "FEATURES"]
