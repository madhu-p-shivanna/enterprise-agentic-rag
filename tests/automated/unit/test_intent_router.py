"""Essential unit tests for secure intent classification."""

from unittest.mock import AsyncMock, Mock

import pytest

from agents import intent_router as router


pytestmark = pytest.mark.unit


def test_build_intent_prompt():
    question = "What is my annual leave entitlement?"

    messages = router.build_intent_prompt(question)

    assert messages == [
        ("system", router.INTENT_SYSTEM_PROMPT),
        ("human", question),
    ]


@pytest.mark.parametrize(
    "question",
    [None, "", "   "],
)
def test_invalid_question_rejected(question):
    with pytest.raises(ValueError):
        router.build_intent_prompt(question)


@pytest.mark.parametrize(
    "content,expected",
    [
        (" DOCUMENT_SEARCH ", "document_search"),
        ("GENERAL_QUESTION", "general_question"),
        (" Calculator ", "calculator"),
    ],
)
def test_valid_intents_normalized(content, expected):
    assert router.validate_intent(content) == expected


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "unknown_intent",
        "calculator: calculate the answer",
    ],
)
def test_invalid_intent_rejected(content):
    with pytest.raises(
        ValueError,
        match="Invalid intent classification response",
    ):
        router.validate_intent(content)


def test_classify_intent_sync(monkeypatch):
    question = "What is the annual leave policy?"

    llm = Mock()
    llm.invoke.return_value = Mock(
        content="document_search"
    )

    factory = Mock(return_value=llm)

    monkeypatch.setattr(
        router, "get_groq_llm", factory
    )

    result = router.classify_intent(question)

    assert result == "document_search"

    factory.assert_called_once_with()

    llm.invoke.assert_called_once_with([
        ("system", router.INTENT_SYSTEM_PROMPT),
        ("human", question),
    ])


@pytest.mark.asyncio
async def test_classify_intent_async(monkeypatch):
    question = "Calculate 10 + 20"

    llm = Mock()

    llm.ainvoke = AsyncMock(
        return_value=Mock(content="calculator")
    )

    factory = Mock(return_value=llm)

    monkeypatch.setattr(
        router, "get_groq_llm", factory
    )

    result = await router.classify_intent_async(
        question
    )

    assert result == "calculator"

    factory.assert_called_once_with()

    llm.ainvoke.assert_awaited_once_with([
        ("system", router.INTENT_SYSTEM_PROMPT),
        ("human", question),
    ])