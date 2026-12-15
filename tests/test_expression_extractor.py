
"""Automated tests for the arithmetic expression extractor."""

from tools.expression_extractor import extract_expression


def test_raw_expression():
    assert extract_expression("25 + 15") == "25 + 15"
    print("PASS: Raw arithmetic expression")


def test_natural_language():
    assert extract_expression("What is 25 + 15?") == "25 + 15"
    print("PASS: Natural-language calculation")


def test_supported_prefixes():
    for prefix in ("Calculate", "Compute", "Evaluate", "What's"):
        assert extract_expression(f"{prefix} 10 / 2") == "10 / 2"

    print("PASS: Supported request prefixes")


def test_nested_expression():
    assert extract_expression(
        "Calculate (25 + 15) * 2"
    ) == "(25 + 15) * 2"

    print("PASS: Nested arithmetic expression")


def test_case_insensitivity():
    assert extract_expression("WHAT IS 10 + 5?") == "10 + 5"
    print("PASS: Case-insensitive prefixes")


def test_whitespace():
    assert extract_expression("  Calculate 10 + 5?  ") == "10 + 5"
    print("PASS: Whitespace handling")


def test_invalid_inputs():
    invalid_inputs = [
        "Calculate 25 + abc",
        "What is machine learning?",
        "__import__('os')",
        "Calculate",
        "10 + 5; print(10)",
    ]

    for question in invalid_inputs:
        try:
            extract_expression(question)
        except ValueError:
            continue

        raise AssertionError(f"Invalid input accepted: {question}")

    print("PASS: Invalid inputs rejected")


def test_empty_question():
    for question in ("", "   "):
        try:
            extract_expression(question)
        except ValueError:
            continue

        raise AssertionError("Empty question accepted")

    print("PASS: Empty questions rejected")


if __name__ == "__main__":
    test_raw_expression()
    test_natural_language()
    test_supported_prefixes()
    test_nested_expression()
    test_case_insensitivity()
    test_whitespace()
    test_invalid_inputs()
    test_empty_question()

    print("\nAll expression extractor tests passed!")
