"""
Permanent unit tests for REST API authentication.

Tests cover authentication configuration, credential
validation, duplicate headers, constant-time comparison,
sanitized exceptions and secure logging.

All credentials are synthetic.
No external API calls are required.
"""

import logging
from unittest.mock import Mock

import pytest

from fastapi import HTTPException, Request

from app import auth, config


pytestmark = pytest.mark.unit


# ==========================================
# SECTION 1: Synthetic credential fixtures
# ==========================================

TEST_API_KEY = "SyntheticApplicationKey_" + "A" * 24

WRONG_API_KEY = "SyntheticApplicationKey_" + "B" * 24


@pytest.fixture(autouse=True)
def configure_test_credentials(monkeypatch):
    """Temporarily configure a synthetic API key."""

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        TEST_API_KEY,
    )


@pytest.fixture
def make_request():
    """Create an isolated Starlette request."""

    def factory(headers=None):

        if headers is None:
            headers = []

        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/ask",
                "headers": [
                    (
                        name.lower().encode("ascii"),
                        value.encode("latin-1"),
                    )
                    for name, value in headers
                ],
            }
        )

    return factory


# ==========================================
# SECTION 2: Authentication configuration
# ==========================================

def test_api_key_header_name():

    assert auth.API_KEY_HEADER_NAME == "X-API-Key"


def test_security_scheme_name():

    assert (
        auth.api_key_header.scheme_name
        == "ApplicationAPIKey"
    )


def test_security_scheme_header():

    assert (
        auth.api_key_header.model.name
        == "X-API-Key"
    )


def test_security_scheme_auto_error_disabled():

    assert auth.api_key_header.auto_error is False


def test_security_messages():

    assert auth.AUTHENTICATION_ERROR_MESSAGE == (
        "Invalid or missing application API key."
    )

    assert auth.AUTHENTICATION_UNAVAILABLE_MESSAGE == (
        "Application authentication is unavailable."
    )


# ==========================================
# SECTION 3: Authentication error builders
# ==========================================

def test_authentication_error_builder():

    error = auth.build_authentication_error()

    assert isinstance(error, HTTPException)

    assert error.status_code == 401

    assert error.detail == (
        auth.AUTHENTICATION_ERROR_MESSAGE
    )

    assert error.headers == {
        "WWW-Authenticate": "APIKey"
    }


def test_authentication_unavailable_builder():

    error = auth.build_authentication_unavailable()

    assert isinstance(error, HTTPException)

    assert error.status_code == 503

    assert error.detail == (
        auth.AUTHENTICATION_UNAVAILABLE_MESSAGE
    )

    assert error.headers is None


# ==========================================
# SECTION 4: Successful authentication
# ==========================================

@pytest.mark.asyncio
async def test_valid_api_key(make_request):

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    result = await auth.require_api_key(
        request,
        TEST_API_KEY,
    )

    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_name",
    [
        "X-API-Key",
        "x-api-key",
        "X-API-KEY",
        "x-Api-Key",
    ],
)
async def test_case_insensitive_header_name(
    make_request,
    header_name,
):

    request = make_request(
        [(header_name, TEST_API_KEY)]
    )

    result = await auth.require_api_key(
        request,
        TEST_API_KEY,
    )

    assert result is None


@pytest.mark.asyncio
async def test_unrelated_headers_allowed(make_request):

    request = make_request(
        [
            ("Content-Type", "application/json"),
            ("X-API-Key", TEST_API_KEY),
            ("User-Agent", "SyntheticTestClient"),
        ]
    )

    result = await auth.require_api_key(
        request,
        TEST_API_KEY,
    )

    assert result is None


# ==========================================
# SECTION 5: Missing credentials
# ==========================================

@pytest.mark.asyncio
async def test_missing_api_key_header(make_request):

    request = make_request()

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            None,
        )

    assert error.value.status_code == 401

    assert error.value.detail == (
        auth.AUTHENTICATION_ERROR_MESSAGE
    )

    assert error.value.headers == {
        "WWW-Authenticate": "APIKey"
    }


@pytest.mark.asyncio
async def test_missing_header_with_supplied_argument(
    make_request,
):

    request = make_request()

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            TEST_API_KEY,
        )

    assert error.value.status_code == 401


@pytest.mark.asyncio
async def test_missing_extracted_api_key(make_request):

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            None,
        )

    assert error.value.status_code == 401


# ==========================================
# SECTION 6: Incorrect credentials
# ==========================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "submitted_key",
    [
        WRONG_API_KEY,
        TEST_API_KEY.lower(),
        TEST_API_KEY.upper(),
        TEST_API_KEY[:-1],
        TEST_API_KEY + "A",
        "incorrect",
        "",
        " ",
    ],
)
async def test_incorrect_credentials(
    make_request,
    submitted_key,
):

    request = make_request(
        [("X-API-Key", submitted_key)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            submitted_key,
        )

    assert error.value.status_code == 401

    assert error.value.detail == (
        auth.AUTHENTICATION_ERROR_MESSAGE
    )


# ==========================================
# SECTION 7: Invalid credential types
# ==========================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "submitted_key",
    [
        None,
        123,
        12.5,
        True,
        [],
        {},
        b"InvalidKey",
        ("InvalidKey",),
    ],
)
async def test_invalid_credential_types(
    make_request,
    submitted_key,
):

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            submitted_key,
        )

    assert error.value.status_code == 401


# ==========================================
# SECTION 8: Whitespace validation
# ==========================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "submitted_key",
    [
        " " + TEST_API_KEY,
        TEST_API_KEY + " ",
        "\t" + TEST_API_KEY,
        TEST_API_KEY + "\t",
        " " + TEST_API_KEY[1:],
        TEST_API_KEY[:-1] + " ",
    ],
)
async def test_whitespace_credentials_rejected(
    make_request,
    submitted_key,
):

    request = make_request(
        [("X-API-Key", submitted_key)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            submitted_key,
        )

    assert error.value.status_code == 401


# ==========================================
# SECTION 9: Non-ASCII credentials
# ==========================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "submitted_key",
    [
        TEST_API_KEY[:-1] + "é",
        TEST_API_KEY[:-1] + "ñ",
        TEST_API_KEY[:-1] + "你",
        TEST_API_KEY[:-1] + "ಕ",
        TEST_API_KEY[:-1] + "🔑",
    ],
)
async def test_non_ascii_credentials_rejected(
    make_request,
    submitted_key,
):

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            submitted_key,
        )

    assert error.value.status_code == 401


# ==========================================
# SECTION 10: Duplicate authentication headers
# ==========================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        [
            ("X-API-Key", TEST_API_KEY),
            ("X-API-Key", TEST_API_KEY),
        ],
        [
            ("X-API-Key", TEST_API_KEY),
            ("X-API-Key", WRONG_API_KEY),
        ],
        [
            ("X-API-Key", WRONG_API_KEY),
            ("X-API-Key", TEST_API_KEY),
        ],
        [
            ("X-API-Key", TEST_API_KEY),
            ("x-api-key", TEST_API_KEY),
        ],
        [
            ("X-API-Key", TEST_API_KEY),
            ("X-API-Key", ""),
        ],
    ],
)
async def test_duplicate_headers_rejected(
    make_request,
    headers,
):

    request = make_request(headers)

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            TEST_API_KEY,
        )

    assert error.value.status_code == 401

    assert error.value.detail == (
        auth.AUTHENTICATION_ERROR_MESSAGE
    )


# ==========================================
# SECTION 11: Invalid server configuration
# ==========================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured_key",
    [
        "",
        " ",
        None,
        123,
        True,
        "short",
        "A" * 31,
        " " + TEST_API_KEY,
        TEST_API_KEY + " ",
        "A" * 40 + "!",
        "A" * 40 + "é",
    ],
)
async def test_invalid_server_configuration(
    make_request,
    monkeypatch,
    configured_key,
):

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        configured_key,
    )

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            TEST_API_KEY,
        )

    assert error.value.status_code == 503

    assert error.value.detail == (
        auth.AUTHENTICATION_UNAVAILABLE_MESSAGE
    )


# ==========================================
# SECTION 12: Configuration failure handling
# ==========================================

@pytest.mark.asyncio
async def test_configuration_validator_failure(
    make_request,
    monkeypatch,
    caplog,
):

    validator = Mock(
        side_effect=RuntimeError(TEST_API_KEY)
    )

    monkeypatch.setattr(
        config,
        "validate_app_api_key_config",
        validator,
    )

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with caplog.at_level(logging.ERROR):

        with pytest.raises(HTTPException) as error:

            await auth.require_api_key(
                request,
                TEST_API_KEY,
            )

    assert error.value.status_code == 503

    assert error.value.detail == (
        auth.AUTHENTICATION_UNAVAILABLE_MESSAGE
    )

    assert TEST_API_KEY not in error.value.detail

    assert TEST_API_KEY not in caplog.text

    validator.assert_called_once_with()


# ==========================================
# SECTION 13: Constant-time comparison
# ==========================================

@pytest.mark.asyncio
async def test_constant_time_comparison_called(
    make_request,
    monkeypatch,
):

    comparison = Mock(return_value=True)

    monkeypatch.setattr(
        auth.secrets,
        "compare_digest",
        comparison,
    )

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    result = await auth.require_api_key(
        request,
        TEST_API_KEY,
    )

    assert result is None

    comparison.assert_called_once_with(
        TEST_API_KEY,
        TEST_API_KEY,
    )


@pytest.mark.asyncio
async def test_constant_time_comparison_mismatch(
    make_request,
    monkeypatch,
):

    comparison = Mock(return_value=False)

    monkeypatch.setattr(
        auth.secrets,
        "compare_digest",
        comparison,
    )

    request = make_request(
        [("X-API-Key", WRONG_API_KEY)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            WRONG_API_KEY,
        )

    assert error.value.status_code == 401

    comparison.assert_called_once_with(
        WRONG_API_KEY,
        TEST_API_KEY,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "submitted_key",
    [
        None,
        "",
        "short",
        TEST_API_KEY + " ",
        TEST_API_KEY[:-1] + "é",
    ],
)
async def test_invalid_credentials_skip_comparison(
    make_request,
    monkeypatch,
    submitted_key,
):

    comparison = Mock(return_value=True)

    monkeypatch.setattr(
        auth.secrets,
        "compare_digest",
        comparison,
    )

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with pytest.raises(HTTPException) as error:

        await auth.require_api_key(
            request,
            submitted_key,
        )

    assert error.value.status_code == 401

    comparison.assert_not_called()


# ==========================================
# SECTION 14: Comparison failure handling
# ==========================================

@pytest.mark.asyncio
async def test_comparison_failure_is_sanitized(
    make_request,
    monkeypatch,
    caplog,
):

    comparison = Mock(
        side_effect=RuntimeError(TEST_API_KEY)
    )

    monkeypatch.setattr(
        auth.secrets,
        "compare_digest",
        comparison,
    )

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with caplog.at_level(logging.ERROR):

        with pytest.raises(HTTPException) as error:

            await auth.require_api_key(
                request,
                TEST_API_KEY,
            )

    assert error.value.status_code == 503

    assert error.value.detail == (
        auth.AUTHENTICATION_UNAVAILABLE_MESSAGE
    )

    assert TEST_API_KEY not in error.value.detail

    assert TEST_API_KEY not in caplog.text


# ==========================================
# SECTION 15: Request processing failure
# ==========================================

@pytest.mark.asyncio
async def test_header_processing_failure(caplog):

    request = Mock()

    request.headers.getlist.side_effect = (
        RuntimeError(TEST_API_KEY)
    )

    with caplog.at_level(logging.ERROR):

        with pytest.raises(HTTPException) as error:

            await auth.require_api_key(
                request,
                TEST_API_KEY,
            )

    assert error.value.status_code == 503

    assert error.value.detail == (
        auth.AUTHENTICATION_UNAVAILABLE_MESSAGE
    )

    assert TEST_API_KEY not in caplog.text


# ==========================================
# SECTION 16: Secure authentication logging
# ==========================================

@pytest.mark.asyncio
async def test_rejected_credentials_not_logged(
    make_request,
    caplog,
):

    request = make_request(
        [("X-API-Key", WRONG_API_KEY)]
    )

    with caplog.at_level(logging.WARNING):

        with pytest.raises(HTTPException) as error:

            await auth.require_api_key(
                request,
                WRONG_API_KEY,
            )

    assert error.value.status_code == 401

    assert TEST_API_KEY not in caplog.text

    assert WRONG_API_KEY not in caplog.text

    assert TEST_API_KEY not in error.value.detail

    assert WRONG_API_KEY not in error.value.detail

    assert (
        "Application API authentication rejected."
        in caplog.text
    )


@pytest.mark.asyncio
async def test_successful_credentials_not_logged(
    make_request,
    caplog,
):

    request = make_request(
        [("X-API-Key", TEST_API_KEY)]
    )

    with caplog.at_level(logging.DEBUG):

        result = await auth.require_api_key(
            request,
            TEST_API_KEY,
        )

    assert result is None

    assert TEST_API_KEY not in caplog.text