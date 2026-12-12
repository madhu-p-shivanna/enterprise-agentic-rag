
from agents.intent_router import classify_intent


def test_document_search():
    question = "How can employees request annual leave?"

    result = classify_intent(question)

    assert result == "document_search", (
        f"Expected document_search, got {result}"
    )

    print("PASS: Document search classification")


def test_general_question():
    question = "What is Retrieval-Augmented Generation?"

    result = classify_intent(question)

    assert result == "general_question", (
        f"Expected general_question, got {result}"
    )

    print("PASS: General question classification")


def test_empty_question():
    try:
        classify_intent("   ")
    except ValueError as error:
        assert "Question cannot be empty" in str(error)
    else:
        raise AssertionError(
            "Expected ValueError for an empty question"
        )

    print("PASS: Empty question validation")


def main():
    test_document_search()
    test_general_question()
    test_empty_question()
    test_graph_general_question()

    print("\nAll intent router tests passed!")


def test_graph_general_question():
    """Verify general questions bypass document retrieval."""

    from graph.rag_graph import rag_graph

    result = rag_graph.invoke({
        "question": "What is Retrieval-Augmented Generation?"
    })

    assert result["intent"] == "general_question"

    assert "General knowledge answering is not enabled yet" in (
        result["answer"]
    )

    assert result["sources"] == []

    print("PASS: LangGraph general question routing")


if __name__ == "__main__":
    main()
