"""Synchronous and asynchronous general knowledge answering."""

from app.llm_factory import get_groq_llm


def build_general_knowledge_messages(
    question: str,
) -> list[tuple[str, str]]:
    """Validate the question and build shared LLM messages."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    system_message = (
        "You are a helpful enterprise AI assistant. "
        "Answer general knowledge and technical questions clearly "
        "and accurately. If you are uncertain, acknowledge it. "
        "Do not claim to have searched company documents. "
        "Do not invent company-specific policies or facts."
    )

    return [
        ("system", system_message),
        ("human", question),
    ]


def validate_general_answer(content: str) -> str:
    """Validate and normalize the generated answer."""

    answer = content.strip()

    if not answer:
        raise ValueError("Groq returned an empty answer.")

    return answer


def answer_general_question(question: str) -> str:
    """Answer a general question synchronously."""

    messages = build_general_knowledge_messages(question)

    llm = get_groq_llm()

    response = llm.invoke(messages)

    return validate_general_answer(str(response.content))


async def answer_general_question_async(question: str) -> str:
    """Answer a general question asynchronously."""

    messages = build_general_knowledge_messages(question)

    llm = get_groq_llm()

    response = await llm.ainvoke(messages)

    return validate_general_answer(str(response.content))
