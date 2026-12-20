"""
Permanent unit tests for input security guardrails.

These tests verify input validation, normalization,
boundary conditions and unsupported control characters.

No external services or LLM calls are required.
"""

import pytest

from guardrails.input_guardrails import (
    MAX_QUESTION_LENGTH,
    contains_unsafe_control_characters,
    validate_question,
)


pytestmark = pytest.mark.unit


# ==========================================
# SECTION 1: Configuration verification
# ==========================================

def test_maximum_question_length():

    assert MAX_QUESTION_LENGTH == 2000


# ==========================================
# SECTION 2: Valid question verification
# ==========================================

@pytest.mark.parametrize(
    "question",
    [
        "What is machine learning?",
        "How can I request annual leave?",
        "What is 25 multiplied by 4?",
        "Explain retrieval augmented generation.",
        "A",
        "ನಮಸ್ಕಾರ",
        "What is AI? 🤖",
    ],
)
def test_valid_questions(question):

    assert validate_question(question) == question


# ==========================================
# SECTION 3: Whitespace normalization
# ==========================================

@pytest.mark.parametrize(
    "question, expected",
    [
        ("  Hello  ", "Hello"),
        ("\tHello\t", "Hello"),
        ("\nHello\n", "Hello"),
        ("\r\nHello\r\n", "Hello"),
        ("  What is AI?  ", "What is AI?"),
    ],
)
def test_whitespace_normalization(
    question,
    expected,
):

    assert validate_question(question) == expected


# ==========================================
# SECTION 4: Empty input rejection
# ==========================================

@pytest.mark.parametrize(
    "question",
    [
        "",
        " ",
        "     ",
        "\t",
        "\n",
        "\r\n\t ",
    ],
)
def test_empty_questions_rejected(question):

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):

        validate_question(question)


# ==========================================
# SECTION 5: Invalid input types
# ==========================================

@pytest.mark.parametrize(
    "question",
    [
        None,
        123,
        12.5,
        True,
        [],
        {},
        b"Hello",
        ("Hello",),
    ],
)
def test_non_string_questions_rejected(question):

    with pytest.raises(
        ValueError,
        match="Question must be a string",
    ):

        validate_question(question)


# ==========================================
# SECTION 6: Valid length boundaries
# ==========================================

@pytest.mark.parametrize(
    "length",
    [
        1,
        1999,
        2000,
    ],
)
def test_valid_question_length(length):

    question = "A" * length

    result = validate_question(question)

    assert result == question

    assert len(result) == length


# ==========================================
# SECTION 7: Invalid length boundaries
# ==========================================

@pytest.mark.parametrize(
    "length",
    [
        2001,
        2500,
        10000,
    ],
)
def test_oversized_questions_rejected(length):

    question = "A" * length

    with pytest.raises(
        ValueError,
        match="Question must not exceed 2000 characters",
    ):

        validate_question(question)


# ==========================================
# SECTION 8: Length after normalization
# ==========================================

def test_length_checked_after_normalization():

    question = "  " + ("A" * 2000) + "  "

    result = validate_question(question)

    assert result == "A" * 2000

    assert len(result) == 2000


# ==========================================
# SECTION 9: Allowed control characters
# ==========================================

@pytest.mark.parametrize(
    "question",
    [
        "Hello\nWorld",
        "Hello\tWorld",
        "Hello\rWorld",
        "Hello\r\nWorld",
    ],
)
def test_allowed_control_characters(question):

    assert not contains_unsafe_control_characters(
        question
    )

    assert validate_question(question) == question


# ==========================================
# SECTION 10: Unsupported control characters
# ==========================================

@pytest.mark.parametrize(
    "character",
    [
        "\x00",  # Null
        "\x01",  # Start of heading
        "\x07",  # Bell
        "\x08",  # Backspace
        "\x0b",  # Vertical tab
        "\x0c",  # Form feed
        "\x1b",  # Escape
        "\x7f",  # Delete
        "\x85",  # Next line
    ],
)
def test_unsupported_control_characters(character):

    question = "Hello" + character + "World"

    assert contains_unsafe_control_characters(
        question
    )

    with pytest.raises(
        ValueError,
        match="Question contains unsupported control characters",
    ):

        validate_question(question)


# ==========================================
# SECTION 11: Unsafe leading/trailing characters
# ==========================================

@pytest.mark.parametrize(
    "question",
    [
        "\x00Hello",
        "Hello\x00",
        "\x0bHello",
        "Hello\x0c",
    ],
)
def test_unsafe_characters_rejected_before_strip(
    question,
):

    with pytest.raises(
        ValueError,
        match="Question contains unsupported control characters",
    ):

        validate_question(question)


# ==========================================
# SECTION 12: Safe character detection
# ==========================================

@pytest.mark.parametrize(
    "question",
    [
        "",
        "Hello World",
        "1234567890",
        "What is AI?",
        "ನಮಸ್ಕಾರ",
        "Hello 🤖",
    ],
)
def test_safe_character_detection(question):

    assert not contains_unsafe_control_characters(
        question
    )