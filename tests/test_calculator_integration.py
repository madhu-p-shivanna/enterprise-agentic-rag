"""Integration tests for the LangGraph calculator workflow."""

from graph.rag_graph import (
    execute_calculator,
    route_after_classification,
    validate_response,
)


def test_calculator_routing():
    """Verify calculator requests use the correct graph branch."""

    state = {"intent": "calculator"}

    result = route_after_classification(state)

    assert result == "calculator"

    print("PASS: Calculator routing")

def test_calculator_execution():
    """Verify the calculator node returns the correct result."""

    state = {"question": "(25 + 15) * 2"}

    result = execute_calculator(state)

    assert result["answer"] == "80.0"
    assert result["sources"] == []

    print("PASS: Calculator execution")

def test_calculator_error_handling():
    """Verify division by zero is handled safely."""

    state = {"question": "10 / 0"}

    result = execute_calculator(state)

    assert result["answer"] == (
        "Calculator error: Division by zero is not allowed."
    )
    assert result["sources"] == []

    print("PASS: Calculator error handling")

def test_calculator_validation():
    """Verify successful calculator responses pass validation."""

    state = {
        "intent": "calculator",
        "answer": "80.0",
        "sources": [],
    }

    result = validate_response(state)

    assert result["validation_status"] == "passed_calculator"

    print("PASS: Calculator response validation")

def test_calculator_error_validation():
    """Verify calculator errors receive the correct validation status."""

    state = {
        "intent": "calculator",
        "answer": "Calculator error: Division by zero is not allowed.",
        "sources": [],
    }

    result = validate_response(state)

    assert result["validation_status"] == "calculator_error"

    print("PASS: Calculator error validation")


def test_natural_language_calculation():
    """Verify natural-language arithmetic is evaluated correctly."""

    state = {"question": "What is 25 + 15?"}

    result = execute_calculator(state)

    assert result["answer"] == "40.0"
    assert result["sources"] == []

    print("PASS: Natural-language calculator execution")


def test_expression_extraction_error():
    """Verify invalid natural-language input is handled safely."""

    state = {"question": "Calculate 25 + abc"}

    result = execute_calculator(state)

    assert result["answer"] == (
        "Calculator error: Could not extract a valid arithmetic expression."
    )
    assert result["sources"] == []

    print("PASS: Expression extraction error handling")




if __name__ == "__main__":
    test_calculator_routing()
    test_calculator_execution()
    test_calculator_error_handling()
    test_calculator_validation()
    test_calculator_error_validation()
    test_natural_language_calculation()
    test_expression_extraction_error()

    print("\nAll calculator integration tests passed!")