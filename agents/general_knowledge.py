"""General knowledge answering using Groq."""

from app.llm_factory import get_groq_llm


def answer_general_question(question: str) -> str:
    """Answer a general question without document retrieval."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    llm = get_groq_llm()

    system_message = (
        "You are a helpful enterprise AI assistant. "
        "Answer general knowledge and technical questions clearly "
        "and accurately. If you are uncertain, acknowledge it. "
        "Do not claim to have searched company documents. "
        "Do not invent company-specific policies or facts."
    )

    response = llm.invoke(
        [
            ("system", system_message),
            ("human", question),
        ]
    )

    answer = str(response.content).strip()

    if not answer:
        raise ValueError("Groq returned an empty answer.")

    return answer