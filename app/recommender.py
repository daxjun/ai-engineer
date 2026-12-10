
import re
from typing import Any

from app.llm import call_llm, LLMError


def _get_field(document: Any, *names: str, default: str = "") -> str:
    """Read a field from either a dictionary or an object."""
    for name in names:
        if isinstance(document, dict) and document.get(name) is not None:
            return str(document[name])

        if hasattr(document, name):
            value = getattr(document, name)
            if value is not None:
                return str(value)

    return default


def _prepare_evidence(documents: list) -> list[dict]:
    """Normalize retrieved documents into a consistent format."""
    evidence = []

    for index, document in enumerate(documents, start=1):
        source_id = _get_field(
            document,
            "id",
            "source_id",
            "article_id",
            "filename",
            "source",
            default=f"evidence_{index}",
        )

        title = _get_field(
            document,
            "title",
            "name",
            default=source_id,
        )

        content = _get_field(
            document,
            "content",
            "text",
            "page_content",
            "body",
        )

        if content.strip():
            evidence.append({
                "id": source_id,
                "title": title,
                "content": content,
            })

    return evidence


def _build_prompt(ticket: str, evidence: list[dict]) -> str:
    """Build a grounded prompt using retrieved evidence."""

    evidence_text = "\n\n".join(
        f"Source ID: [{doc['id']}]\n"
        f"Title: {doc['title']}\n"
        f"Content:\n{doc['content']}"
        for doc in evidence
    )

    return f"""
You are an IT support recommendation assistant.

Analyze the ticket using ONLY the evidence provided below.

Rules:
1. Do not invent causes, facts, or troubleshooting steps.
2. If evidence does not answer the ticket, say so clearly.
3. Give concise, actionable recommendations supported by evidence.
4. Cite every important recommendation using the exact source ID.
5. Use this citation format: [source_id].
6. Never invent or modify source IDs.
7. Do not claim that an action has been performed.
8. Do not reveal secrets or personal information.

TICKET:
{ticket}

RETRIEVED EVIDENCE:
{evidence_text}

Return:
- Likely explanation (only if supported)
- Recommended steps
- When to escalate
- Citations
""".strip()


def _extractive_fallback(evidence: list[dict]) -> str:
    """Return retrieved excerpts without generating unsupported advice."""

    if not evidence:
        return (
            "No relevant knowledge-base evidence was retrieved. "
            "Please escalate this ticket for human review."
        )

    excerpts = []

    for doc in evidence[:3]:
        excerpt = doc["content"].strip()[:700]

        excerpts.append(
            f"From [{doc['id']}] - {doc['title']}:\n{excerpt}"
        )

    return (
        "Automated recommendation is unavailable. "
        "The following retrieved knowledge-base excerpts may help "
        "the support engineer:\n\n"
        + "\n\n".join(excerpts)
        + "\n\nPlease verify the guidance and escalate if necessary."
    )



def _validate_citations(
    response: str,
    evidence: list[dict],
) -> tuple[bool, list[str]]:
    """Check that every bracketed citation matches retrieved evidence."""

    cited_ids = re.findall(r"\[([^\[\]]+)\]", response)

    allowed_ids = {
        str(doc["id"]) for doc in evidence
    }

    invalid_ids = [
        citation for citation in cited_ids
        if citation not in allowed_ids
    ]

    valid = bool(cited_ids) and not invalid_ids

    return valid, invalid_ids



def recommend(
    ticket: str,
    retrieved_documents: list,
) -> dict:
    """
    Generate an evidence-grounded recommendation.

    Args:
        ticket: Redacted ticket description.
        retrieved_documents: Documents returned by the retriever.

    Returns:
        Dictionary containing recommendation, citations,
        fallback status and warning.
    """

    evidence = _prepare_evidence(retrieved_documents)

    # No evidence means no LLM generation.
    if not evidence:
        return {
            "recommendation": _extractive_fallback([]),
            "citations": [],
            "fallback": True,
            "warning": "No retrieved evidence available.",
        }

    prompt = _build_prompt(ticket, evidence)

    allowed_ids = {
        doc["id"] for doc in evidence
    }

    try:
        response = call_llm(
            prompt=prompt,
            system_prompt=(
                "You are a careful IT support assistant. "
                "Never invent evidence or citations."
            ),
        )

        # Validate every citation before accepting the response.
        valid, invalid_ids = _validate_citations(
            response,
            evidence,
        )

        if not valid:
            return {
                "recommendation": _extractive_fallback(evidence),
                "citations": [],
                "fallback": True,
                "warning": (
                    "Generated response had missing or invalid citations. "
                    "Human verification is required."
                ),
            }

        citations = re.findall(
            r"\[([^\[\]]+)\]",
            response,
        )

        citations = list(dict.fromkeys(
            citation
            for citation in citations
            if citation in allowed_ids
        ))

        return {
            "recommendation": response,
            "citations": citations,
            "fallback": False,
            "warning": None,
        }

    except LLMError:
        return {
            "recommendation": _extractive_fallback(evidence),
            "citations": [
                doc["id"] for doc in evidence[:3]
            ],
            "fallback": True,
            "warning": "LLM request failed. Extractive fallback used.",
        }
