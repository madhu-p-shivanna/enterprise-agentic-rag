
from langchain_core.documents import Document

from evaluation.groundedness import evaluate_groundedness


def test_groundedness():
    """Test grounded and ungrounded answers."""

    documents = [
        Document(
            page_content=(
                "Employees receive an annual learning allowance "
                "of INR 15,000."
            ),
            metadata={"file_name": "employee_benefits.txt"},
        )
    ]

    # Test 1: Answer supported by document.
    correct_answer = (
        "Employees receive an annual learning allowance "
        "of INR 15,000."
    )

    print("\n========== TEST 1: GROUNDED ANSWER ==========")

    result1 = evaluate_groundedness(
        correct_answer,
        documents,
    )

    print("Grounded:", result1["grounded"])
    print("Reason:", result1["reason"])

    assert result1["grounded"] is True, (
        "Expected supported answer to be grounded."
    )

    # Test 2: Answer contains an unsupported bonus.
    incorrect_answer = (
        "Employees receive an annual learning allowance "
        "of INR 15,000 and an additional INR 10,000 bonus."
    )

    print("\n========== TEST 2: UNGROUNDED ANSWER ==========")

    result2 = evaluate_groundedness(
        incorrect_answer,
        documents,
    )

    print("Grounded:", result2["grounded"])
    print("Reason:", result2["reason"])

    assert result2["grounded"] is False, (
        "Expected unsupported answer to be ungrounded."
    )

    print("\nSUCCESS: All groundedness tests passed!")


if __name__ == "__main__":
    test_groundedness()
