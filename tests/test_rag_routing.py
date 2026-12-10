
from graph.rag_graph import rag_graph


def run_question(question: str) -> dict:
    return rag_graph.invoke({
        "question": question,
        "documents": [],
        "answer": "",
        "sources": [],
        "validation_status": "",
    })


def main():
    # Test 1: Information present in sample.txt
    question_1 = "How can employees request annual leave?"
    print("\nTEST 1: Question covered by the sample document")
    print("Question:", question_1)

    result_1 = run_question(question_1)
    print("Answer:", result_1["answer"])
    print("Sources:", result_1["sources"])
    print("Validation:", result_1["validation_status"])

    assert result_1["sources"], "Expected a source for this question."
    assert "hr portal" in result_1["answer"].lower(), (
        "Expected the answer to mention the HR portal."
    )

    # Test 2: Information absent from sample.txt
    question_2 = "What is the company maternity leave allowance?"
    print("\nTEST 2: Question not covered by the sample document")
    print("Question:", question_2)

    result_2 = run_question(question_2)
    print("Answer:", result_2["answer"])
    print("Sources:", result_2["sources"])
    print("Validation:", result_2["validation_status"])

    assert not result_2["sources"], (
        "Expected the fallback path with no sources."
    )
    assert "couldn't find relevant documents" in (
        result_2["answer"].lower()
    ), "Expected the fallback response."

    print("\nBoth routing tests passed!")


if __name__ == "__main__":
    main()