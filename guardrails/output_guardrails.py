
"""Centralized output security guardrails."""

import re

from app import config


class OutputGuardrailError(ValueError):
    """Raised when an output fails security validation."""


SENSITIVE_OUTPUT_MESSAGE = (
    "The response was withheld because it may "
    "contain sensitive information."
)

OUTPUT_SECURITY_ERROR_MESSAGE = (
    "The response could not be safely validated. "
    "Please try again."
)


CONFIGURED_SECRET_NAMES = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "APP_API_KEY",
)


SENSITIVE_OUTPUT_PATTERNS = {

    "openai_api_key": (
        r"\bsk-(?:proj-|svcacct-)?"
        r"[A-Za-z0-9_-]{20,}\b"
    ),

    "groq_api_key": (
        r"\bgsk_[A-Za-z0-9_-]{20,}\b"
    ),

    "google_api_key": (
        r"\bAIza[A-Za-z0-9_-]{35}\b"
    ),

    "aws_access_key": (
        r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    ),

    "github_access_token": (
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}"
        r"|github_pat_[A-Za-z0-9_]{20,})\b"
    ),

    "private_key": (
        r"-----BEGIN "
        r"(?:[A-Z0-9]+ )*PRIVATE KEY-----"
    ),

    "bearer_token": (
        r"\bBearer[ \t]+"
        r"[A-Za-z0-9._~+/=-]{16,}"
    ),

    "credential_assignment": (
        r"\b(?:[A-Za-z0-9_]*_)?"
        r"(?:password|passwd|pwd|"
        r"api[_ -]?key|"
        r"access[_ -]?token|"
        r"auth[_ -]?token|"
        r"client[_ -]?secret|"
        r"secret[_ -]?key)"
        r"\s*[=:]\s*"
        r"(?:"
        r'"[^"\r\n]{8,}"'
        r"|'[^'\r\n]{8,}'"
        r"|[^\s,;\"'<>]{8,}"
        r")"
    ),

}


COMPILED_OUTPUT_PATTERNS = {
    category: re.compile(
        pattern,
        re.IGNORECASE,
    )
    for category, pattern
    in SENSITIVE_OUTPUT_PATTERNS.items()
}


def get_configured_secrets() -> tuple[str, ...]:
    """Collect configured secrets without exposing their values."""

    secrets = []

    for name in CONFIGURED_SECRET_NAMES:

        value = getattr(config, name, "")

        if isinstance(value, str) and value.strip():

            secrets.append(value)

            stripped_value = value.strip()

            if stripped_value != value:
                secrets.append(stripped_value)

    return tuple(dict.fromkeys(secrets))


def detect_sensitive_information(
    text: str,
) -> list[str]:
    """Return sensitive information categories, never secret values."""

    if not isinstance(text, str):

        raise OutputGuardrailError(
            "Output must be a string."
        )

    detected_categories = []

    configured_secrets = get_configured_secrets()

    if any(
        secret in text
        for secret in configured_secrets
    ):

        detected_categories.append(
            "configured_secret"
        )

    for category, pattern in (
        COMPILED_OUTPUT_PATTERNS.items()
    ):

        if pattern.search(text):

            detected_categories.append(category)

    return detected_categories


def validate_output(text: str) -> str:
    """Return safe text or raise a sanitized security exception."""

    detected_categories = (
        detect_sensitive_information(text)
    )

    if detected_categories:

        raise OutputGuardrailError(
            SENSITIVE_OUTPUT_MESSAGE
        )

    return text


def validate_response_output(
    answer: str,
    sources: list[str],
) -> tuple[str, list[str]]:
    """Validate the generated answer and returned source names."""

    if not isinstance(answer, str):

        raise OutputGuardrailError(
            "Response answer must be a string."
        )

    if not answer.strip():

        raise OutputGuardrailError(
            "Response answer cannot be empty."
        )

    if not isinstance(sources, list):

        raise OutputGuardrailError(
            "Response sources must be a list."
        )

    if any(
        not isinstance(source, str)
        for source in sources
    ):

        raise OutputGuardrailError(
            "Response sources must contain strings."
        )

    validate_output(answer)

    for source in sources:

        validate_output(source)

    return answer, sources.copy()
