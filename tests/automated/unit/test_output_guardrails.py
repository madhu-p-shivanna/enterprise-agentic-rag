"""
Permanent unit tests for output security guardrails.

Tests cover configured secret detection, credential
patterns, response validation, source validation,
sanitized exceptions and output preservation.

All credential examples are synthetic.
No external services or LLM calls are required.
"""

import pytest

from app import config

from guardrails.output_guardrails import (
    OutputGuardrailError,
    SENSITIVE_OUTPUT_MESSAGE,
    OUTPUT_SECURITY_ERROR_MESSAGE,
    CONFIGURED_SECRET_NAMES,
    SENSITIVE_OUTPUT_PATTERNS,
    COMPILED_OUTPUT_PATTERNS,
    get_configured_secrets,
    detect_sensitive_information,
    validate_output,
    validate_response_output,
)


pytestmark = pytest.mark.unit


# ==========================================
# SECTION 1: Credential isolation
# ==========================================

@pytest.fixture(autouse=True)
def isolate_configured_credentials(monkeypatch):
    """Prevent tests from depending on real credentials."""

    for name in CONFIGURED_SECRET_NAMES:

        monkeypatch.setattr(
            config,
            name,
            "",
            raising=False,
        )


# ==========================================
# SECTION 2: Configuration verification
# ==========================================

def test_expected_configured_secret_names():

    assert CONFIGURED_SECRET_NAMES == (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "APP_API_KEY",
    )


def test_expected_sensitive_categories():

    expected = {
        "openai_api_key",
        "groq_api_key",
        "google_api_key",
        "aws_access_key",
        "github_access_token",
        "private_key",
        "bearer_token",
        "credential_assignment",
    }

    assert set(SENSITIVE_OUTPUT_PATTERNS) == expected

    assert set(COMPILED_OUTPUT_PATTERNS) == expected


def test_custom_exception_inheritance():

    assert issubclass(
        OutputGuardrailError,
        ValueError,
    )


def test_security_messages():

    assert SENSITIVE_OUTPUT_MESSAGE == (
        "The response was withheld because it may "
        "contain sensitive information."
    )

    assert OUTPUT_SECURITY_ERROR_MESSAGE == (
        "The response could not be safely validated. "
        "Please try again."
    )


# ==========================================
# SECTION 3: Configured secret collection
# ==========================================

def test_no_configured_secrets():

    assert get_configured_secrets() == ()


def test_collect_all_configured_secrets(monkeypatch):

    expected = (
        "SyntheticOpenAIValue",
        "SyntheticGeminiValue",
        "SyntheticGroqValue",
        "SyntheticApplicationValue",
    )

    for name, value in zip(
        CONFIGURED_SECRET_NAMES,
        expected,
    ):

        monkeypatch.setattr(config, name, value)

    assert get_configured_secrets() == expected


def test_duplicate_configured_secrets(monkeypatch):

    for name in CONFIGURED_SECRET_NAMES:

        monkeypatch.setattr(
            config,
            name,
            "SyntheticDuplicateValue",
        )

    assert get_configured_secrets() == (
        "SyntheticDuplicateValue",
    )


def test_collect_raw_and_stripped_secrets(monkeypatch):

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        "  SyntheticApplicationValue  ",
    )

    assert get_configured_secrets() == (
        "  SyntheticApplicationValue  ",
        "SyntheticApplicationValue",
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        123,
        True,
        [],
        {},
        "",
        "   ",
        "\t\n",
    ],
)
def test_invalid_configured_secrets(
    monkeypatch,
    value,
):

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        value,
    )

    assert get_configured_secrets() == ()


def test_missing_configuration_attribute(monkeypatch):

    monkeypatch.delattr(
        config,
        "APP_API_KEY",
        raising=False,
    )

    assert get_configured_secrets() == ()


# ==========================================
# SECTION 4: Safe output verification
# ==========================================

@pytest.mark.parametrize(
    "text",
    [
        "Employees receive annual leave.",
        "The learning allowance is INR 15,000.",
        "Machine learning is a branch of AI.",
        "The calculation result is 100.",
        "Contact the IT help desk.",
        "Keep your password confidential.",
        "Never disclose your API key.",
        "Use secure authentication.",
        "",
        "ನಮಸ್ಕಾರ",
        "Artificial intelligence 🤖",
    ],
)
def test_safe_output(text):

    assert detect_sensitive_information(text) == []

    assert validate_output(text) == text


# ==========================================
# SECTION 5: Pattern-based secret detection
# ==========================================

@pytest.mark.parametrize(
    "text, category",
    [
        (
            "sk-" + "A" * 24,
            "openai_api_key",
        ),
        (
            "sk-proj-" + "B" * 24,
            "openai_api_key",
        ),
        (
            "sk-svcacct-" + "C" * 24,
            "openai_api_key",
        ),
        (
            "gsk_" + "D" * 24,
            "groq_api_key",
        ),
        (
            "AIza" + "E" * 35,
            "google_api_key",
        ),
        (
            "AKIA" + "F" * 16,
            "aws_access_key",
        ),
        (
            "ASIA" + "G" * 16,
            "aws_access_key",
        ),
        (
            "ghp_" + "H" * 24,
            "github_access_token",
        ),
        (
            "github_pat_" + "J" * 24,
            "github_access_token",
        ),
        (
            "-----BEGIN PRIVATE KEY-----",
            "private_key",
        ),
        (
            "-----BEGIN RSA PRIVATE KEY-----",
            "private_key",
        ),
        (
            "Bearer " + "K" * 24,
            "bearer_token",
        ),
        (
            "password=SyntheticPassword123",
            "credential_assignment",
        ),
        (
            'api_key="SyntheticValue123"',
            "credential_assignment",
        ),
        (
            "client_secret='SyntheticValue123'",
            "credential_assignment",
        ),
        (
            "access_token: SyntheticValue123",
            "credential_assignment",
        ),
    ],
)
def test_sensitive_output_patterns(
    text,
    category,
):

    assert detect_sensitive_information(text) == [
        category
    ]

    with pytest.raises(
        OutputGuardrailError
    ) as exception_info:

        validate_output(text)

    assert str(exception_info.value) == (
        SENSITIVE_OUTPUT_MESSAGE
    )


# ==========================================
# SECTION 6: Configured secret detection
# ==========================================

@pytest.mark.parametrize(
    "secret_name",
    CONFIGURED_SECRET_NAMES,
)
def test_configured_secret_detection(
    monkeypatch,
    secret_name,
):

    secret = "SyntheticConfiguredSecretValue"

    monkeypatch.setattr(
        config,
        secret_name,
        secret,
    )

    text = f"Confidential value: {secret}"

    assert detect_sensitive_information(text) == [
        "configured_secret"
    ]

    with pytest.raises(
        OutputGuardrailError
    ) as exception_info:

        validate_output(text)

    assert str(exception_info.value) == (
        SENSITIVE_OUTPUT_MESSAGE
    )

    assert secret not in str(exception_info.value)


def test_stripped_configured_secret_detection(
    monkeypatch,
):

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        "  SyntheticApplicationValue  ",
    )

    assert detect_sensitive_information(
        "SyntheticApplicationValue"
    ) == ["configured_secret"]


# ==========================================
# SECTION 7: Case-insensitive detection
# ==========================================

@pytest.mark.parametrize(
    "text, category",
    [
        (
            "BEARER " + "A" * 24,
            "bearer_token",
        ),
        (
            "PASSWORD=SyntheticPassword123",
            "credential_assignment",
        ),
        (
            "GSK_" + "B" * 24,
            "groq_api_key",
        ),
    ],
)
def test_case_insensitive_detection(
    text,
    category,
):

    assert detect_sensitive_information(text) == [
        category
    ]


# ==========================================
# SECTION 8: Multiple sensitive categories
# ==========================================

def test_multiple_sensitive_categories():

    text = (
        "sk-" + "A" * 24
        + " "
        + "gsk_" + "B" * 24
        + " "
        + "Bearer " + "C" * 24
    )

    assert detect_sensitive_information(text) == [
        "openai_api_key",
        "groq_api_key",
        "bearer_token",
    ]


def test_configured_secret_and_pattern_detection(
    monkeypatch,
):

    secret = "sk-" + "A" * 24

    monkeypatch.setattr(
        config,
        "OPENAI_API_KEY",
        secret,
    )

    assert detect_sensitive_information(secret) == [
        "configured_secret",
        "openai_api_key",
    ]


def test_repeated_category_detected_once():

    secret = "gsk_" + "A" * 24

    text = f"{secret} {secret}"

    assert detect_sensitive_information(text) == [
        "groq_api_key"
    ]


# ==========================================
# SECTION 9: Invalid output types
# ==========================================

@pytest.mark.parametrize(
    "text",
    [
        None,
        123,
        12.5,
        True,
        [],
        {},
        b"Output",
        ("Output",),
    ],
)
def test_invalid_output_types(text):

    with pytest.raises(
        OutputGuardrailError,
        match="Output must be a string",
    ):

        detect_sensitive_information(text)

    with pytest.raises(
        OutputGuardrailError,
        match="Output must be a string",
    ):

        validate_output(text)


# ==========================================
# SECTION 10: Valid response output
# ==========================================

@pytest.mark.parametrize(
    "answer, sources",
    [
        (
            "Annual leave is requested via HR.",
            ["policy.txt"],
        ),
        (
            "The answer is 100.",
            [],
        ),
        (
            "Enterprise policy information.",
            ["policy.pdf", "benefits.txt"],
        ),
        (
            "  Original answer  ",
            ["policy.txt"],
        ),
        (
            "First line\nSecond line",
            ["policy.txt"],
        ),
        (
            "ನಮಸ್ಕಾರ",
            [],
        ),
    ],
)
def test_valid_response_output(
    answer,
    sources,
):

    result_answer, result_sources = (
        validate_response_output(
            answer,
            sources,
        )
    )

    assert result_answer == answer

    assert result_sources == sources

    assert result_sources is not sources


# ==========================================
# SECTION 11: Invalid response answer types
# ==========================================

@pytest.mark.parametrize(
    "answer",
    [
        None,
        123,
        12.5,
        True,
        [],
        {},
        b"Answer",
    ],
)
def test_invalid_response_answer_types(answer):

    with pytest.raises(
        OutputGuardrailError,
        match="Response answer must be a string",
    ):

        validate_response_output(
            answer,
            [],
        )


# ==========================================
# SECTION 12: Empty response answers
# ==========================================

@pytest.mark.parametrize(
    "answer",
    [
        "",
        " ",
        "     ",
        "\n",
        "\t",
        "\r\n\t ",
    ],
)
def test_empty_response_answers(answer):

    with pytest.raises(
        OutputGuardrailError,
        match="Response answer cannot be empty",
    ):

        validate_response_output(
            answer,
            [],
        )


# ==========================================
# SECTION 13: Invalid source list types
# ==========================================

@pytest.mark.parametrize(
    "sources",
    [
        None,
        "policy.txt",
        123,
        True,
        {},
        ("policy.txt",),
        {"policy.txt"},
    ],
)
def test_invalid_source_list_types(sources):

    with pytest.raises(
        OutputGuardrailError,
        match="Response sources must be a list",
    ):

        validate_response_output(
            "Valid answer.",
            sources,
        )


# ==========================================
# SECTION 14: Invalid source item types
# ==========================================

@pytest.mark.parametrize(
    "source",
    [
        None,
        123,
        12.5,
        True,
        [],
        {},
        b"policy.txt",
    ],
)
def test_invalid_source_item_types(source):

    with pytest.raises(
        OutputGuardrailError,
        match="Response sources must contain strings",
    ):

        validate_response_output(
            "Valid answer.",
            ["policy.txt", source],
        )


# ==========================================
# SECTION 15: Sensitive response answers
# ==========================================

@pytest.mark.parametrize(
    "answer",
    [
        "sk-" + "A" * 24,
        "gsk_" + "B" * 24,
        "Bearer " + "C" * 24,
        "password=SyntheticPassword123",
    ],
)
def test_sensitive_response_answers(answer):

    with pytest.raises(
        OutputGuardrailError
    ) as exception_info:

        validate_response_output(
            answer,
            ["policy.txt"],
        )

    assert str(exception_info.value) == (
        SENSITIVE_OUTPUT_MESSAGE
    )

    assert answer not in str(exception_info.value)


# ==========================================
# SECTION 16: Sensitive response sources
# ==========================================

@pytest.mark.parametrize(
    "source",
    [
        "sk-" + "A" * 24 + ".txt",
        "gsk_" + "B" * 24 + ".pdf",
        "Bearer " + "C" * 24,
        "password=SyntheticPassword123",
    ],
)
def test_sensitive_response_sources(source):

    with pytest.raises(
        OutputGuardrailError
    ) as exception_info:

        validate_response_output(
            "Valid enterprise answer.",
            ["policy.txt", source],
        )

    assert str(exception_info.value) == (
        SENSITIVE_OUTPUT_MESSAGE
    )

    assert source not in str(exception_info.value)


def test_configured_secret_in_response_source(
    monkeypatch,
):

    secret = "SyntheticApplicationSecretValue"

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        secret,
    )

    with pytest.raises(
        OutputGuardrailError
    ) as exception_info:

        validate_response_output(
            "Valid enterprise answer.",
            [f"{secret}.txt"],
        )

    assert str(exception_info.value) == (
        SENSITIVE_OUTPUT_MESSAGE
    )

    assert secret not in str(exception_info.value)


# ==========================================
# SECTION 17: Source list preservation
# ==========================================

def test_source_order_and_duplicates_preserved():

    sources = [
        "first.txt",
        "second.txt",
        "first.txt",
    ]

    answer, result_sources = (
        validate_response_output(
            "Valid answer.",
            sources,
        )
    )

    assert answer == "Valid answer."

    assert result_sources == sources

    assert result_sources is not sources


def test_returned_source_list_is_independent():

    sources = ["policy.txt"]

    _, result_sources = validate_response_output(
        "Valid answer.",
        sources,
    )

    result_sources.append("additional.txt")

    assert sources == ["policy.txt"]

    assert result_sources == [
        "policy.txt",
        "additional.txt",
    ]


# ==========================================
# SECTION 18: Sanitized exception messages
# ==========================================

def test_exception_does_not_expose_sensitive_text():

    secret = "gsk_" + "A" * 24

    text = (
        "Confidential response containing "
        + secret
    )

    with pytest.raises(
        OutputGuardrailError
    ) as exception_info:

        validate_output(text)

    message = str(exception_info.value)

    assert message == SENSITIVE_OUTPUT_MESSAGE

    assert secret not in message

    assert text not in message