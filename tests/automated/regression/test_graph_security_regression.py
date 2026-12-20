
"""
Permanent LangGraph security regression tests.

Verify defensive security failure handling, document
screening, malformed internal state and error sanitization.

No live LLM calls or persistent vector database changes
are required.
"""

import importlib

from unittest.mock import AsyncMock, Mock

import pytest

from langchain_core.documents import Document

from app import config

from guardrails.output_guardrails import (
    OUTPUT_SECURITY_ERROR_MESSAGE,
    SENSITIVE_OUTPUT_MESSAGE,
)


pytestmark = pytest.mark.regression


graph_module = importlib.import_module(
    "graph.rag_graph"
)


QUESTION = "How can I request annual leave?"

ANSWER = "Request annual leave through the HR portal."

SOURCE = "employee_policy.txt"

SYNTHETIC_SECRET = (
    "SyntheticRegressionCredential_" + "A" * 32
)


# ==========================================
# SECTION 1: Isolated test dependencies
# ==========================================


@pytest.fixture
def dependencies(monkeypatch):

    for setting_name in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "APP_API_KEY",
    ):

        monkeypatch.setattr(
            config,
            setting_name,
            "",
        )

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        SYNTHETIC_SECRET,
    )

    mocks = {
        "classify_intent": Mock(
            return_value="document_search"
        ),

        "classify_intent_async": AsyncMock(
            return_value="document_search"
        ),

        "answer_general_question": Mock(
            return_value=ANSWER
        ),

        "answer_general_question_async": AsyncMock(
            return_value=ANSWER
        ),

        "answer_rag_question": Mock(
            return_value=(ANSWER, [SOURCE])
        ),

        "answer_rag_question_async": AsyncMock(
            return_value=(ANSWER, [SOURCE])
        ),

        "create_vector_store": Mock(),
    }

    store = Mock()

    store.similarity_search_with_relevance_scores.return_value = []

    mocks["create_vector_store"].return_value = store

    for name, dependency in mocks.items():

        monkeypatch.setattr(
            graph_module,
            name,
            dependency,
        )

    mocks["store"] = store

    return mocks


@pytest.fixture
def safe_document():

    return Document(
        page_content=(
            "Employees must request annual leave "
            "through the HR portal."
        ),
        metadata={
            "file_name": SOURCE,
            "page": 0,
        },
    )


# ==========================================
# SECTION 2: Shared testing helpers
# ==========================================


async def execute_graph(mode):

    initial_state = {
        "question": QUESTION,
    }

    if mode == "sync":

        return graph_module.rag_graph.invoke(
            initial_state
        )

    return await graph_module.rag_graph.ainvoke(
        initial_state
    )


def assert_sanitized_output(
    result,
    expected_status,
    expected_message,
):

    assert result["question"] == ""

    assert result["documents"] == []

    assert result["sources"] == []

    assert result["answer"] == expected_message

    assert (
        result["validation_status"]
        == expected_status
    )

    assert SYNTHETIC_SECRET not in str(result)


def assert_no_answer_generation(dependencies):

    for name in (
        "answer_general_question",
        "answer_general_question_async",
        "answer_rag_question",
        "answer_rag_question_async",
    ):

        dependencies[name].assert_not_called()


def build_output_state(documents):

    return {
        "question": QUESTION,
        "intent": "document_search",
        "documents": documents,
        "answer": ANSWER,
        "sources": [SOURCE],
        "validation_status": "passed_basic_checks",
        "input_allowed": True,
    }


# ==========================================
# SECTION 3: Unexpected input screening
# ==========================================


@pytest.mark.parametrize(
    "mode",
    ["sync", "async"],
)
async def test_input_screening_failure_blocks_graph(
    monkeypatch,
    dependencies,
    caplog,
    mode,
):

    screening = Mock(
        side_effect=RuntimeError(
            SYNTHETIC_SECRET
        )
    )

    monkeypatch.setattr(
        graph_module,
        "validate_output",
        screening,
    )

    result = await execute_graph(mode)

    assert_sanitized_output(
        result,
        "failed_input_security",
        OUTPUT_SECURITY_ERROR_MESSAGE,
    )

    assert result["input_allowed"] is False

    assert result["intent"] == "blocked"

    screening.assert_called_once_with(
        QUESTION
    )

    dependencies[
        "classify_intent"
    ].assert_not_called()

    dependencies[
        "classify_intent_async"
    ].assert_not_called()

    dependencies[
        "create_vector_store"
    ].assert_not_called()

    assert_no_answer_generation(
        dependencies
    )

    assert (
        "Sensitive input screening failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text


# ==========================================
# SECTION 4: Document screening failures
# ==========================================


@pytest.mark.parametrize(
    "mode",
    ["sync", "async"],
)
async def test_failed_document_screening_excludes_document(
    monkeypatch,
    dependencies,
    safe_document,
    caplog,
    mode,
):

    failed_document = Document(
        page_content=(
            "Document requiring additional screening."
        ),
        metadata={
            "file_name": "screening_failure.txt",
            "page": 0,
        },
    )

    dependencies[
        "store"
    ].similarity_search_with_relevance_scores.return_value = [
        (failed_document, 0.95),
        (safe_document, 0.85),
    ]

    original_validate_output = (
        graph_module.validate_output
    )

    def screening(value):

        if value == failed_document.page_content:

            raise RuntimeError(
                SYNTHETIC_SECRET
            )

        return original_validate_output(value)

    monkeypatch.setattr(
        graph_module,
        "validate_output",
        screening,
    )

    result = await execute_graph(mode)

    assert result["documents"] == [
        safe_document
    ]

    assert result["answer"] == ANSWER

    assert result["sources"] == [SOURCE]

    assert (
        result["validation_status"]
        == "passed_basic_checks"
    )

    if mode == "sync":

        dependencies[
            "answer_rag_question"
        ].assert_called_once_with(
            question=QUESTION,
            documents=[safe_document],
        )

        dependencies[
            "answer_rag_question_async"
        ].assert_not_called()

    else:

        dependencies[
            "answer_rag_question_async"
        ].assert_awaited_once_with(
            question=QUESTION,
            documents=[safe_document],
        )

        dependencies[
            "answer_rag_question"
        ].assert_not_called()

    assert (
        "Document secret screening failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text

    assert SYNTHETIC_SECRET not in str(result)


@pytest.mark.parametrize(
    "mode",
    ["sync", "async"],
)
async def test_all_document_screening_failures_trigger_fallback(
    monkeypatch,
    dependencies,
    safe_document,
    caplog,
    mode,
):

    dependencies[
        "store"
    ].similarity_search_with_relevance_scores.return_value = [
        (safe_document, 0.95),
    ]

    original_validate_output = (
        graph_module.validate_output
    )

    def screening(value):

        if value == safe_document.page_content:

            raise RuntimeError(
                SYNTHETIC_SECRET
            )

        return original_validate_output(value)

    monkeypatch.setattr(
        graph_module,
        "validate_output",
        screening,
    )

    result = await execute_graph(mode)

    assert result["documents"] == []

    assert result["sources"] == []

    assert (
        result["validation_status"]
        == "warning_no_sources"
    )

    assert (
        "I couldn't find relevant documents"
        in result["answer"]
    )

    assert_no_answer_generation(
        dependencies
    )

    assert (
        "Document secret screening failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text

    assert SYNTHETIC_SECRET not in str(result)


# ==========================================
# SECTION 5: Malformed internal document state
# ==========================================


def test_invalid_document_collection_rejected(
    dependencies,
):

    state = build_output_state(
        documents="invalid document collection"
    )

    result = graph_module.validate_output_security(
        state
    )

    assert_sanitized_output(
        result,
        "failed_output_security",
        OUTPUT_SECURITY_ERROR_MESSAGE,
    )


def test_invalid_document_object_rejected(
    dependencies,
):

    state = build_output_state(
        documents=["invalid document object"]
    )

    result = graph_module.validate_output_security(
        state
    )

    assert_sanitized_output(
        result,
        "failed_output_security",
        OUTPUT_SECURITY_ERROR_MESSAGE,
    )


def test_invalid_document_metadata_rejected(
    dependencies,
    safe_document,
):

    # Deliberately bypass normal model validation
    # to simulate corrupted internal document state.

    invalid_document = safe_document.model_copy(
        update={
            "metadata": "invalid metadata"
        }
    )

    state = build_output_state(
        documents=[invalid_document]
    )

    result = graph_module.validate_output_security(
        state
    )

    assert_sanitized_output(
        result,
        "failed_output_security",
        OUTPUT_SECURITY_ERROR_MESSAGE,
    )


# ==========================================
# SECTION 6: Malformed response output
# ==========================================


def test_malformed_sources_rejected(
    dependencies,
    safe_document,
    caplog,
):

    state = build_output_state(
        documents=[safe_document]
    )

    state["sources"] = "invalid source collection"

    result = graph_module.validate_output_security(
        state
    )

    assert_sanitized_output(
        result,
        "failed_output_security",
        OUTPUT_SECURITY_ERROR_MESSAGE,
    )

    assert (
        "Malformed response rejected"
        in caplog.text
    )


# ==========================================
# SECTION 7: Unexpected output screening
# ==========================================


def test_unexpected_output_screening_failure(
    monkeypatch,
    dependencies,
    safe_document,
    caplog,
):

    state = build_output_state(
        documents=[safe_document]
    )

    monkeypatch.setattr(
        graph_module,
        "validate_response_output",
        Mock(
            side_effect=RuntimeError(
                SYNTHETIC_SECRET
            )
        ),
    )

    result = graph_module.validate_output_security(
        state
    )

    assert_sanitized_output(
        result,
        "failed_output_security",
        OUTPUT_SECURITY_ERROR_MESSAGE,
    )

    assert (
        "Output security validation failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text


# ==========================================
# SECTION 8: Additional metadata security
# ==========================================


def test_sensitive_additional_metadata_blocked(
    dependencies,
    safe_document,
):

    document = safe_document.model_copy(
        update={
            "metadata": {
                "file_name": SOURCE,
                "page": 0,
                "internal_reference": (
                    SYNTHETIC_SECRET
                ),
            }
        }
    )

    state = build_output_state(
        documents=[document]
    )

    result = graph_module.validate_output_security(
        state
    )

    assert_sanitized_output(
        result,
        "blocked_sensitive_output",
        SENSITIVE_OUTPUT_MESSAGE,
    )
