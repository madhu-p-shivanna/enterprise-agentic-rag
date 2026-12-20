"""Essential unit tests for RAG answer generation."""

import json
from unittest.mock import AsyncMock, Mock

import pytest

from langchain_core.documents import Document

from agents import rag_answer as agent


pytestmark = pytest.mark.unit


@pytest.fixture
def sample_document():
    return Document(
        page_content=(
            "Employees can request annual leave "
            "through the HR portal."
        ),
        metadata={
            "file_name": "employee_policy.pdf",
            "page": 2,
        },
    )


def test_rag_messages_and_unique_sources(
    monkeypatch, sample_document
):
    question = "How can employees request annual leave?"

    excluded_document = Document(
        page_content="Excluded document content.",
        metadata={"file_name": "excluded.txt"},
    )

    documents = [
        sample_document,
        sample_document,
        excluded_document,
    ]

    document_filter = Mock(
        return_value=(
            [sample_document, sample_document],
            [excluded_document],
        )
    )

    monkeypatch.setattr(
        agent, "filter_safe_documents", document_filter
    )

    messages, sources = agent.build_rag_messages(
        question, documents
    )

    assert messages[0] == (
        "system", agent.RAG_SYSTEM_PROMPT
    )

    assert messages[1][0] == "human"

    payload = json.loads(messages[1][1])

    assert payload["question"] == question

    assert payload["documents"] == [
        {
            "source": "employee_policy.pdf, page 2",
            "content": sample_document.page_content,
        },
        {
            "source": "employee_policy.pdf, page 2",
            "content": sample_document.page_content,
        },
    ]

    assert sources == [
        "employee_policy.pdf, page 2"
    ]

    document_filter.assert_called_once_with(documents)


def test_no_safe_documents_prevents_llm_call(
    monkeypatch, sample_document
):
    document_filter = Mock(
        return_value=([], [sample_document])
    )

    factory = Mock()

    monkeypatch.setattr(
        agent, "filter_safe_documents", document_filter
    )

    monkeypatch.setattr(
        agent, "get_groq_llm", factory
    )

    with pytest.raises(
        ValueError,
        match="No safe document context available",
    ):
        agent.answer_rag_question(
            "What is the leave policy?",
            [sample_document],
        )

    factory.assert_not_called()


@pytest.mark.parametrize(
    "content,error_message",
    [
        (None, "Invalid RAG response"),
        ("", "Groq returned an empty RAG answer"),
        ("   ", "Groq returned an empty RAG answer"),
    ],
)
def test_invalid_rag_answers_rejected(
    content, error_message
):
    with pytest.raises(
        ValueError,
        match=error_message,
    ):
        agent.validate_rag_answer(content)


def test_answer_rag_question_sync(
    monkeypatch, sample_document
):
    question = "How can employees request annual leave?"

    monkeypatch.setattr(
        agent,
        "filter_safe_documents",
        Mock(return_value=([sample_document], [])),
    )

    llm = Mock()

    llm.invoke.return_value = Mock(
        content="  Request leave through the HR portal.  "
    )

    factory = Mock(return_value=llm)

    monkeypatch.setattr(
        agent, "get_groq_llm", factory
    )

    answer, sources = agent.answer_rag_question(
        question, [sample_document]
    )

    assert answer == "Request leave through the HR portal."

    assert sources == [
        "employee_policy.pdf, page 2"
    ]

    factory.assert_called_once_with()
    llm.invoke.assert_called_once()


@pytest.mark.asyncio
async def test_answer_rag_question_async(
    monkeypatch, sample_document
):
    question = "How can employees request annual leave?"

    monkeypatch.setattr(
        agent,
        "filter_safe_documents",
        Mock(return_value=([sample_document], [])),
    )

    llm = Mock()

    llm.ainvoke = AsyncMock(
        return_value=Mock(
            content="  Use the HR portal.  "
        )
    )

    factory = Mock(return_value=llm)

    monkeypatch.setattr(
        agent, "get_groq_llm", factory
    )

    answer, sources = await agent.answer_rag_question_async(
        question, [sample_document]
    )

    assert answer == "Use the HR portal."

    assert sources == [
        "employee_policy.pdf, page 2"
    ]

    factory.assert_called_once_with()
    llm.ainvoke.assert_awaited_once()