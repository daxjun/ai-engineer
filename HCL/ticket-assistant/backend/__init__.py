"""Backend module: pipeline orchestration, FastAPI, audit DB, MTTR (FR-06/08/09). Owner: backend member.

    pipeline.py   redaction -> classifier -> retriever -> RAG -> confidence gate; Resources.load/stub/auto
    api.py        FastAPI routes (http://localhost:8000/docs)
    db.py         SQLite audit trail + feedback
    mttr.py       baseline vs projected assisted MTTR
    stubs.py      fixture-backed classifier/retriever, so this module runs on its own
"""
