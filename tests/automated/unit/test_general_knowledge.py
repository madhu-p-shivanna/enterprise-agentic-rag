"""Essential unit tests for the general knowledge agent."""

from unittest.mock import AsyncMock, Mock

import pytest

from agents import general_knowledge as agent


pytestmark = pytest.mark.unit


def test_build_general_knowledge_messages():
    question = "What is machine learning?"

    messages = agent.build_general_knowledge_messages(
        question
    )

    assert messages == [
        ("system", agent.GENERAL_KNOWLEDGE_SYSTEM_PROMPT),
        ("human", question),
    ]


@pytest.mark.parametrize(
    "question",
    [None, "", "   "],
)
def test_invalid_question_rejected(question):
    with pytest.raises(ValueError):
        agent.build_general_knowledge_messages(question)


def test_valid_answer_normalized():
    content = "  Paris is the capital of France.  "

    result = agent.validate_general_answer(content)

    assert result == "Paris is the capital of France."


@pytest.mark.parametrize(
    "content",
    [None, 123],
)
def test_invalid_answer_type_rejected(content):
    with pytest.raises(
        ValueError,
        match="Invalid general knowledge response",
    ):
        agent.validate_general_answer(content)


@pytest.mark.parametrize(
    "content",
    ["", "   "],
)
def test_empty_answer_rejected(content):
    with pytest.raises(
        ValueError,
        match="Groq returned an empty answer",
    ):
        agent.validate_general_answer(content)


def test_answer_general_question_sync(monkeypatch):
    question = "What is the capital of France?"

    llm = Mock()

    llm.invoke.return_value = Mock(
        content="  Paris is the capital of France.  "
    )

    factory = Mock(return_value=llm)

    monkeypatch.setattr(
        agent, "get_groq_llm", factory
    )

    result = agent.answer_general_question(question)

    assert result == "Paris is the capital of France."

    factory.assert_called_once_with()

    llm.invoke.assert_called_once_with([
        ("system", agent.GENERAL_KNOWLEDGE_SYSTEM_PROMPT),
        ("human", question),
    ])


@pytest.mark.asyncio
async def test_answer_general_question_async(monkeypatch):
    question = "What is Python?"

    llm = Mock()

    llm.ainvoke = AsyncMock(
        return_value=Mock(
            content="  Python is a programming language.  "
        )
    )

    factory = Mock(return_value=llm)

    monkeypatch.setattr(
        agent, "get_groq_llm", factory
    )

    result = await agent.answer_general_question_async(
        question
    )

    assert result == "Python is a programming language."

    factory.assert_called_once_with()

    llm.ainvoke.assert_awaited_once_with([
        ("system", agent.GENERAL_KNOWLEDGE_SYSTEM_PROMPT),
        ("human", question),
    ])