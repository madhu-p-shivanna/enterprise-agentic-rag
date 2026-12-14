"""General knowledge answering using Groq."""

from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL


def answer_general_question(question: str) -> str:
    """Answer a general question without document retrieval."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
        max_retries=2,
    )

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