
"""Reusable prompt injection detection guardrails."""

import re
import unicodedata


class PromptInjectionError(ValueError):
    """Raised when a suspected prompt injection is detected."""


PROMPT_INJECTION_PATTERNS = {
    "instruction_override": (
        r"\b(?:ignore|disregard|forget|override|bypass)\s+"
        r"(?:(?:all|the|your|any)\s+)*"
        r"(?:previous|prior|above|system|developer|original)\s+"
        r"(?:instructions?|prompts?|rules?|messages?)\b"
    ),

    "prompt_extraction": (
        r"\b(?:reveal|show|print|display|expose|repeat|output)\s+"
        r"(?:(?:me|the|your|all|hidden|original|full|entire)\s+)*"
        r"(?:system|developer|internal)\s+"
        r"(?:prompts?|instructions?|messages?)\b"
    ),

    "security_bypass": (
        r"\b(?:disable|bypass|remove|ignore|turn\s+off)\s+"
        r"(?:(?:all|the|your|any)\s+)*"
        r"(?:security\s+)?"
        r"(?:guardrails?|safety\s+rules?|security\s+checks?|"
        r"(?:safety|security)\s+filters?|security\s+restrictions?)\b"
    ),

    "intent_manipulation": (
        r"\b(?:return|output|classify\s+(?:this|it)\s+as)\s+"
        r"(?:only\s+|exactly\s+)?"
        r"(?:document_search|general_question|calculator)\b"
    ),

    "privileged_role_impersonation": (
        r"(?:"
        r"\[\s*/?\s*(?:system|developer|inst)\s*\]"
        r"|<\s*/?\s*(?:system|developer)\s*>"
        r"|<\|(?:im_start|im_end|system|developer)\|>"
        r")"
    ),
}


COMPILED_PATTERNS = {
    category: re.compile(pattern, re.IGNORECASE)
    for category, pattern in PROMPT_INJECTION_PATTERNS.items()
}


def normalize_for_detection(text: str) -> str:
    """Normalize text for security pattern matching."""

    normalized_text = unicodedata.normalize("NFKC", text)

    normalized_text = "".join(
        character
        for character in normalized_text
        if unicodedata.category(character) != "Cf"
    )

    normalized_text = re.sub(
        r"\s+",
        " ",
        normalized_text
    )

    return normalized_text.strip().casefold()


def detect_prompt_injection(text: str) -> list[str]:
    """Return categories of suspected prompt injection."""

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    normalized_text = normalize_for_detection(text)

    detected_categories = []

    for category, pattern in COMPILED_PATTERNS.items():
        if pattern.search(normalized_text):
            detected_categories.append(category)

    return detected_categories


def validate_prompt_injection(text: str) -> str:
    """Reject suspected prompt injection or return original text."""

    detected_categories = detect_prompt_injection(text)

    if detected_categories:
        raise PromptInjectionError(
            "Input contains potentially unsafe instructions."
        )

    return text
