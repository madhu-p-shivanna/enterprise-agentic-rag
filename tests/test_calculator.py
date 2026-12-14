"""Automated unit tests for the safe calculator."""

from tools.calculator import calculate


def test_basic_arithmetic():
    assert calculate("25 + 15") == 40.0
    assert calculate("100 - 35") == 65.0
    assert calculate("12 * 8") == 96.0
    assert calculate("100 / 4") == 25.0

    print("PASS: Basic arithmetic operations")


def test_nested_expressions():
    assert calculate("(10 + 5) * 2") == 30.0
    assert calculate("-10 + 3") == -7.0
    assert calculate("10 / (2 + 3)") == 2.0

    print("PASS: Nested expressions and negative numbers")


def test_invalid_expressions():
    cases = [
        "",
        "   ",
        "2 ** 3",
        "sum([1, 2, 3])",
        "unknown_variable",
        "10 +",
        "True",
        "False",
    ]

    for expression in cases:
        try:
            calculate(expression)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Expected ValueError for: {expression!r}"
            )

    print("PASS: Invalid expressions rejected")


def test_division_by_zero():
    try:
        calculate("10 / 0")
    except ValueError as error:
        assert "Division by zero" in str(error)
    else:
        raise AssertionError(
            "Expected ValueError for division by zero"
        )

    print("PASS: Division by zero validation")

def test_expression_length_limit():
    """Reject expressions exceeding the maximum permitted length."""

    expression = "1" * 201

    try:
        calculate(expression)
        raise AssertionError("Expected ValueError for long expression.")
    except ValueError as error:
        assert "maximum length" in str(error)

    print("PASS: Expression length limit")

def test_ast_node_limit():
    """Reject expressions containing too many AST nodes."""

    expression = "1" + "+1" * 40

    try:
        calculate(expression)
        raise AssertionError("Expected ValueError for complex expression.")
    except ValueError as error:
        assert "maximum AST nodes" in str(error)

    print("PASS: AST node limit")

def test_numeric_magnitude_limit():
    """Reject calculations exceeding the maximum numeric magnitude."""

    expression = "999999999999 * 999999999999"

    try:
        calculate(expression)
        raise AssertionError("Expected ValueError for excessive magnitude.")
    except ValueError as error:
        assert "maximum magnitude" in str(error)

    print("PASS: Numeric magnitude limit")

def test_non_finite_result():
    """Reject calculations producing infinity or other non-finite values."""

    expression = "1 / 1e-320"

    try:
        calculate(expression)
        raise AssertionError("Expected ValueError for non-finite result.")
    except ValueError as error:
        assert "non-finite result" in str(error)

    print("PASS: Non-finite result validation")

def main():
    test_basic_arithmetic()
    test_nested_expressions()
    test_invalid_expressions()
    test_division_by_zero()

    test_expression_length_limit()
    test_ast_node_limit()
    test_numeric_magnitude_limit()
    test_non_finite_result()

    print("\nAll calculator tests passed!")


if __name__ == "__main__":
    main()