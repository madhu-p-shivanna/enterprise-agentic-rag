
"""Extract arithmetic expressions from simple user questions."""

import re


REQUEST_PREFIXES = (
    "what is",
    "what's",
    "calculate",
    "compute",
    "evaluate",
)


def extract_expression(question: str) -> str:
    """Extract arithmetic from a supported natural-language request."""

    text = question.strip()

    if not text:
        raise ValueError("Question cannot be empty.")

    # Remove one supported request prefix.
    for prefix in REQUEST_PREFIXES:
        match = re.match(
            rf"^{re.escape(prefix)}\b",
            text,
            flags=re.IGNORECASE,
        )

        if match:
            text = text[match.end():].strip()
            break

    # Remove a trailing question mark.
    text = text.removesuffix("?").strip()

    # Only permit arithmetic characters after extraction.
    if not re.fullmatch(r"[0-9+\-*/().\s]+", text):
        raise ValueError(
            "Could not extract a valid arithmetic expression."
        )

    return text
