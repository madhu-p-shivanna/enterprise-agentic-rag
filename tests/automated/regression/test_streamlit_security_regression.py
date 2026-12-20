
"""
Permanent Streamlit security regression tests.

Verify defensive input security failure handling,
confidential information protection, conversation
history preservation and security component recovery.

No live LLM calls or persistent database changes
are required.
"""

import importlib

from pathlib import Path
from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from app import config

from guardrails.output_guardrails import (
    OutputGuardrailError,
    OUTPUT_SECURITY_ERROR_MESSAGE,
)


pytestmark = pytest.mark.regression


graph_module = importlib.import_module(
    "graph.rag_graph"
)

vector_module = importlib.import_module(
    "retrieval.vector_store"
)

input_module = importlib.import_module(
    "guardrails.input_guardrails"
)

output_module = importlib.import_module(
    "guardrails.output_guardrails"
)

prompt_module = importlib.import_module(
    "guardrails.prompt_guardrails"
)


APP_PATH = (
    Path(__file__).resolve().parents[3]
    / "app"
    / "streamlit_app.py"
)


SYNTHETIC_SECRET = (
    "SyntheticStreamlitRegressionCredential_"
    + "A" * 32
)

QUESTION = "How can I request annual leave?"

ANSWER = "Request annual leave through the HR portal."

SOURCE = "employee_policy.txt"

SECOND_QUESTION = "What is the capital of France?"

SECOND_ANSWER = "Paris is the capital of France."


# ==========================================
# SECTION 1: Isolated test environment
# ==========================================


@pytest.fixture
def environment(monkeypatch):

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

    graph_mock = Mock(
        return_value={
            "question": QUESTION,
            "intent": "document_search",
            "answer": ANSWER,
            "sources": [SOURCE],
            "validation_status": "passed_basic_checks",
            "input_allowed": True,
        }
    )

    store = Mock()

    create_store = Mock(
        return_value=store
    )

    list_documents = Mock(
        return_value=[]
    )

    delete_document = Mock(
        return_value=0
    )

    monkeypatch.setattr(
        graph_module.rag_graph,
        "invoke",
        graph_mock,
    )

    monkeypatch.setattr(
        vector_module,
        "create_vector_store",
        create_store,
    )

    monkeypatch.setattr(
        vector_module,
        "list_indexed_documents",
        list_documents,
    )

    monkeypatch.setattr(
        vector_module,
        "delete_indexed_document",
        delete_document,
    )

    return {
        "graph": graph_mock,
        "store": store,
        "create_store": create_store,
        "list_documents": list_documents,
        "delete_document": delete_document,
    }


# ==========================================
# SECTION 2: Shared testing helpers
# ==========================================


def start_app():

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=30,
    ).run()

    assert len(app.exception) == 0

    return app


def submit_question(app, question):

    app.chat_input[0].set_value(
        question
    ).run()

    assert len(app.exception) == 0

    return app


def assert_security_error(app):

    errors = [
        element.value
        for element in app.error
    ]

    assert errors == [
        OUTPUT_SECURITY_ERROR_MESSAGE
    ]


def assert_empty_history(app):

    assert len(app.chat_message) == 0

    assert app.session_state["messages"] == []


def assert_no_sensitive_information(app):

    for element_type in (
        "markdown",
        "caption",
        "warning",
        "error",
        "info",
        "success",
    ):

        elements = getattr(
            app,
            element_type,
        )

        for element in elements:

            assert SYNTHETIC_SECRET not in str(
                element.value
            )

    assert SYNTHETIC_SECRET not in str(
        app.session_state["messages"]
    )


def assert_graph_invocation(
    graph_mock,
    question,
):

    graph_mock.assert_called_once_with(
        {
            "question": question,
            "documents": [],
            "answer": "",
            "sources": [],
            "validation_status": "",
        }
    )


def expected_first_history():

    return [
        {
            "role": "user",
            "content": QUESTION,
        },
        {
            "role": "assistant",
            "content": ANSWER,
            "sources": [SOURCE],
        },
    ]


# ==========================================
# SECTION 3: Unexpected output guardrail error
# during input screening
# ==========================================


def test_unexpected_input_output_guardrail_error(
    monkeypatch,
    environment,
    caplog,
):

    screening = Mock(
        side_effect=OutputGuardrailError(
            SYNTHETIC_SECRET
        )
    )

    monkeypatch.setattr(
        output_module,
        "validate_output",
        screening,
    )

    app = start_app()

    submit_question(
        app,
        QUESTION,
    )

    assert_security_error(app)

    assert_empty_history(app)

    screening.assert_called_once_with(
        QUESTION
    )

    environment[
        "graph"
    ].assert_not_called()

    assert (
        "Streamlit input security validation failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text

    assert_no_sensitive_information(app)


# ==========================================
# SECTION 4: Unexpected security component
# failures
# ==========================================


@pytest.mark.parametrize(
    "module,guardrail_name",
    [
        (
            input_module,
            "validate_question",
        ),
        (
            output_module,
            "validate_output",
        ),
        (
            prompt_module,
            "validate_prompt_injection",
        ),
    ],
    ids=[
        "basic_input_validation",
        "sensitive_input_screening",
        "prompt_security_screening",
    ],
)
def test_unexpected_security_component_failure(
    monkeypatch,
    environment,
    caplog,
    module,
    guardrail_name,
):

    failed_guardrail = Mock(
        side_effect=RuntimeError(
            SYNTHETIC_SECRET
        )
    )

    monkeypatch.setattr(
        module,
        guardrail_name,
        failed_guardrail,
    )

    app = start_app()

    submit_question(
        app,
        QUESTION,
    )

    assert_security_error(app)

    assert_empty_history(app)

    failed_guardrail.assert_called_once_with(
        QUESTION
    )

    environment[
        "graph"
    ].assert_not_called()

    assert (
        "Streamlit security validation failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text

    assert_no_sensitive_information(app)


# ==========================================
# SECTION 5: Conversation history preservation
# ==========================================


def test_security_failure_preserves_history(
    monkeypatch,
    environment,
    caplog,
):

    app = start_app()

    submit_question(
        app,
        QUESTION,
    )

    assert len(app.chat_message) == 2

    assert app.session_state["messages"] == (
        expected_first_history()
    )

    failed_guardrail = Mock(
        side_effect=RuntimeError(
            SYNTHETIC_SECRET
        )
    )

    monkeypatch.setattr(
        prompt_module,
        "validate_prompt_injection",
        failed_guardrail,
    )

    submit_question(
        app,
        SECOND_QUESTION,
    )

    assert_security_error(app)

    assert len(app.chat_message) == 2

    assert app.session_state["messages"] == (
        expected_first_history()
    )

    failed_guardrail.assert_called_once_with(
        SECOND_QUESTION
    )

    assert_graph_invocation(
        environment["graph"],
        QUESTION,
    )

    assert (
        "Streamlit security validation failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text

    assert_no_sensitive_information(app)


# ==========================================
# SECTION 6: Security component recovery
# ==========================================


def test_security_component_failure_and_recovery(
    monkeypatch,
    environment,
    caplog,
):

    app = start_app()

    submit_question(
        app,
        QUESTION,
    )

    assert app.session_state["messages"] == (
        expected_first_history()
    )

    original_guardrail = (
        output_module.validate_output
    )

    failed_guardrail = Mock(
        side_effect=RuntimeError(
            SYNTHETIC_SECRET
        )
    )

    monkeypatch.setattr(
        output_module,
        "validate_output",
        failed_guardrail,
    )

    submit_question(
        app,
        SECOND_QUESTION,
    )

    assert_security_error(app)

    assert len(app.chat_message) == 2

    assert app.session_state["messages"] == (
        expected_first_history()
    )

    failed_guardrail.assert_called_once_with(
        SECOND_QUESTION
    )

    assert_graph_invocation(
        environment["graph"],
        QUESTION,
    )

    assert_no_sensitive_information(app)

    # Restore the original security component.

    monkeypatch.setattr(
        output_module,
        "validate_output",
        original_guardrail,
    )

    environment["graph"].return_value = {
        "question": SECOND_QUESTION,
        "intent": "general_question",
        "answer": SECOND_ANSWER,
        "sources": [],
        "validation_status": "passed_general_knowledge",
        "input_allowed": True,
    }

    submit_question(
        app,
        SECOND_QUESTION,
    )

    assert len(app.error) == 0

    assert len(app.chat_message) == 4

    expected_history = (
        expected_first_history()
        + [
            {
                "role": "user",
                "content": SECOND_QUESTION,
            },
            {
                "role": "assistant",
                "content": SECOND_ANSWER,
                "sources": [],
            },
        ]
    )

    assert (
        app.session_state["messages"]
        == expected_history
    )

    assert environment["graph"].call_count == 2

    environment[
        "graph"
    ].assert_called_with(
        {
            "question": SECOND_QUESTION,
            "documents": [],
            "answer": "",
            "sources": [],
            "validation_status": "",
        }
    )

    assert SYNTHETIC_SECRET not in caplog.text

    assert_no_sensitive_information(app)
