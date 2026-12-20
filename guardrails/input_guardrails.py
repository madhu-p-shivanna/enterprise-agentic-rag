"""Reusable input validation guardrails for Enterprise Agentic RAG."""

import unicodedata


MAX_QUESTION_LENGTH = 2000

ALLOWED_CONTROL_CHARACTERS = {"\n", "\r", "\t"}


class InputGuardrailError(ValueError):
    """Raised when user input fails security validation."""


def contains_unsafe_control_characters(text: str) -> bool:
    """Detect unsafe control characters in user input."""

    return any(
        unicodedata.category(character) == "Cc"
        and character not in ALLOWED_CONTROL_CHARACTERS
        for character in text
    )


def validate_question(question: str) -> str:
    """Validate and normalize a user question."""

    # 1. Validate input data type
    if not isinstance(question, str):
        raise InputGuardrailError(
            "Question must be a string."
        )

    # 2. Reject unsafe control characters
    if contains_unsafe_control_characters(question):
        raise InputGuardrailError(
            "Question contains unsupported control characters."
        )

    # 3. Normalize leading and trailing whitespace
    normalized_question = question.strip()

    # 4. Reject empty or whitespace-only questions
    if not normalized_question:
        raise InputGuardrailError(
            "Question cannot be empty."
        )

    # 5. Enforce maximum question length
    if len(normalized_question) > MAX_QUESTION_LENGTH:
        raise InputGuardrailError(
            f"Question must not exceed "
            f"{MAX_QUESTION_LENGTH} characters."
        )

    return normalized_question