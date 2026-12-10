
import json
import re

from langchain_core.documents import Document
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL


def evaluate_groundedness(
    answer: str,
    documents: list[Document],
) -> dict:
    """Check whether an answer is supported by retrieved documents."""

    if not documents:
        return {
            "grounded": False,
            "reason": "No retrieved documents available.",
        }

    if not answer.strip():
        return {
            "grounded": False,
            "reason": "Generated answer is empty.",
        }

    context = "\n\n".join(
        document.page_content for document in documents
    )

    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
    )

    prompt = f"""
You are evaluating an enterprise RAG system.

Determine whether every factual claim in the ANSWER is
supported by the DOCUMENT CONTEXT.

Rules:
1. Use only the document context as evidence.
2. Do not use external knowledge.
3. If the answer contains an unsupported factual claim,
   mark it as not grounded.
4. Ignore formatting and source citation markers.
5. Return ONLY a JSON object with:
   "grounded": true or false
   "reason": a brief explanation

DOCUMENT CONTEXT:
{context}

ANSWER:
{answer}
"""

    response = llm.invoke(prompt)

    raw_response = str(response.content).strip()

    # Handle an optional Markdown JSON code fence.
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw_response,
        flags=re.IGNORECASE,
    ).strip()

    result = json.loads(cleaned)

    if (
        not isinstance(result, dict)
        or type(result.get("grounded")) is not bool
        or not isinstance(result.get("reason"), str)
    ):
        raise ValueError(
            "Groundedness judge returned an invalid result."
        )

    return result
