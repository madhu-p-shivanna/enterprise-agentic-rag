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

if __name__ == "__main__":
    test_calculator_routing()
    test_calculator_execution()
    test_calculator_error_handling()
    test_calculator_validation()
    test_calculator_error_validation()

    print("\nAll calculator integration tests passed!")