
"""
Permanent FastAPI security regression tests.

Verify unknown error handling, defensive security
failures, confidential information protection and
recovery after temporary security component failures.

No live LLM calls or persistent database changes
are required.
"""

import json

from unittest.mock import AsyncMock, Mock

import pytest

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

from app import api, config

from app.rate_limiter import (
    SlidingWindowRateLimiter,
    ConcurrencyLimiter,
)

from guardrails.output_guardrails import (
    OUTPUT_SECURITY_ERROR_MESSAGE,
)


pytestmark = pytest.mark.regression


SYNTHETIC_SECRET = (
    "SyntheticAPIRegressionCredential_" + "A" * 32
)

QUESTION = "How can I request annual leave?"

ANSWER = "Request annual leave through the HR portal."

SOURCE = "employee_policy.txt"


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

    rate_limiter = SlidingWindowRateLimiter(
        10,
        60,
        clock=lambda: 100.0,
    )

    concurrency_limiter = ConcurrencyLimiter(
        3
    )

    graph_mock = AsyncMock(
        return_value={
            "question": QUESTION,
            "intent": "document_search",
            "answer": ANSWER,
            "sources": [SOURCE],
            "validation_status": "passed_basic_checks",
            "input_allowed": True,
        }
    )

    monkeypatch.setattr(
        api,
        "api_rate_limiter",
        rate_limiter,
    )

    monkeypatch.setattr(
        api,
        "api_concurrency_limiter",
        concurrency_limiter,
    )

    monkeypatch.setattr(
        api.rag_graph,
        "ainvoke",
        graph_mock,
    )

    with TestClient(api.app) as client:

        yield {
            "client": client,
            "graph": graph_mock,
            "rate_limiter": rate_limiter,
            "concurrency_limiter": concurrency_limiter,
            "headers": {
                "X-API-Key": SYNTHETIC_SECRET,
            },
        }


# ==========================================
# SECTION 2: Shared testing helpers
# ==========================================


def ask(environment):

    return environment["client"].post(
        "/ask",
        json={
            "question": QUESTION,
        },
        headers=environment["headers"],
    )


def assert_safe_failure(
    response,
    expected_message,
):

    assert response.status_code == 500

    assert response.json() == {
        "detail": expected_message,
    }

    assert SYNTHETIC_SECRET not in response.text


def assert_successful_recovery(
    response,
    environment,
):

    assert response.status_code == 200

    assert response.json() == {
        "question": QUESTION,
        "intent": "document_search",
        "answer": ANSWER,
        "sources": [SOURCE],
        "validation_status": "passed_basic_checks",
    }

    environment[
        "graph"
    ].assert_awaited_once_with(
        {
            "question": QUESTION,
        }
    )

    assert (
        environment[
            "concurrency_limiter"
        ].active_requests
        == 0
    )

    assert SYNTHETIC_SECRET not in response.text


# ==========================================
# SECTION 3: Unknown security error type
# ==========================================


def test_unknown_security_error_is_sanitized():

    error = api.build_security_error(
        SYNTHETIC_SECRET
    )

    assert error.status_code == 422

    assert error.detail == [
        {
            "type": "blocked_invalid_input",
            "loc": ["body", "question"],
            "msg": (
                "Question failed input "
                "security validation."
            ),
        }
    ]

    assert SYNTHETIC_SECRET not in str(
        error.detail
    )


# ==========================================
# SECTION 4: Unknown validation error type
# ==========================================


async def test_unknown_validation_error_is_sanitized(
    caplog,
):

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/ask",
            "headers": [],
        }
    )

    error = RequestValidationError(
        [
            {
                "type": SYNTHETIC_SECRET,
                "loc": (
                    "body",
                    SYNTHETIC_SECRET,
                ),
                "msg": SYNTHETIC_SECRET,
                "input": SYNTHETIC_SECRET,
                "ctx": {
                    "error": SYNTHETIC_SECRET,
                },
            }
        ]
    )

    response = await (
        api.handle_request_validation_error(
            request,
            error,
        )
    )

    assert response.status_code == 422

    assert json.loads(response.body) == {
        "detail": [
            {
                "type": "validation_error",
                "loc": ["body"],
                "msg": "Request validation failed.",
            }
        ]
    }

    assert (
        SYNTHETIC_SECRET
        not in response.body.decode("utf-8")
    )

    assert (
        "Request rejected by API validation"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text


# ==========================================
# SECTION 5: Sensitive input screening failure
# ==========================================


def test_sensitive_input_screening_failure(
    monkeypatch,
    environment,
    caplog,
):

    screening = Mock(
        side_effect=RuntimeError(
            SYNTHETIC_SECRET
        )
    )

    prompt_screening = Mock()

    monkeypatch.setattr(
        api,
        "validate_output",
        screening,
    )

    monkeypatch.setattr(
        api,
        "validate_prompt_injection",
        prompt_screening,
    )

    response = ask(environment)

    assert_safe_failure(
        response,
        OUTPUT_SECURITY_ERROR_MESSAGE,
    )

    screening.assert_called_once_with(
        QUESTION
    )

    prompt_screening.assert_not_called()

    environment[
        "graph"
    ].assert_not_called()

    assert (
        environment[
            "concurrency_limiter"
        ].active_requests
        == 0
    )

    assert (
        "API sensitive input screening failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text


# ==========================================
# SECTION 6: Prompt security screening failure
# ==========================================


def test_prompt_security_screening_failure(
    monkeypatch,
    environment,
    caplog,
):

    prompt_screening = Mock(
        side_effect=RuntimeError(
            SYNTHETIC_SECRET
        )
    )

    monkeypatch.setattr(
        api,
        "validate_prompt_injection",
        prompt_screening,
    )

    response = ask(environment)

    assert_safe_failure(
        response,
        api.INTERNAL_ERROR_MESSAGE,
    )

    prompt_screening.assert_called_once_with(
        QUESTION
    )

    environment[
        "graph"
    ].assert_not_called()

    assert (
        environment[
            "concurrency_limiter"
        ].active_requests
        == 0
    )

    assert (
        "API security validation failed"
        in caplog.text
    )

    assert SYNTHETIC_SECRET not in caplog.text


# ==========================================
# SECTION 7: Security component recovery
# ==========================================


@pytest.mark.parametrize(
    "guardrail_name,expected_message",
    [
        (
            "validate_output",
            OUTPUT_SECURITY_ERROR_MESSAGE,
        ),
        (
            "validate_prompt_injection",
            api.INTERNAL_ERROR_MESSAGE,
        ),
    ],
)
def test_security_component_failure_and_recovery(
    monkeypatch,
    environment,
    caplog,
    guardrail_name,
    expected_message,
):

    original_guardrail = getattr(
        api,
        guardrail_name,
    )

    failed_guardrail = Mock(
        side_effect=RuntimeError(
            SYNTHETIC_SECRET
        )
    )

    monkeypatch.setattr(
        api,
        guardrail_name,
        failed_guardrail,
    )

    failed_response = ask(environment)

    assert_safe_failure(
        failed_response,
        expected_message,
    )

    failed_guardrail.assert_called_once_with(
        QUESTION
    )

    environment[
        "graph"
    ].assert_not_called()

    assert (
        environment[
            "concurrency_limiter"
        ].active_requests
        == 0
    )

    # Restore the real security component.

    monkeypatch.setattr(
        api,
        guardrail_name,
        original_guardrail,
    )

    recovered_response = ask(environment)

    assert_successful_recovery(
        recovered_response,
        environment,
    )

    assert SYNTHETIC_SECRET not in caplog.text
