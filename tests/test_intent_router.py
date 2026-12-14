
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
    """Verify general questions use the general knowledge agent."""

    from unittest.mock import patch
    from graph.rag_graph import rag_graph

    with patch(
        "graph.rag_graph.classify_intent",
        return_value="general_question",
    ), patch(
        "graph.rag_graph.answer_general_question",
        return_value="RAG combines retrieval and generation.",
    ) as mock_general, patch(
        "graph.rag_graph.retrieve_documents",
    ) as mock_retrieve:

        result = rag_graph.invoke({
            "question": "What is Retrieval-Augmented Generation?"
        })

    assert result["intent"] == "general_question"

    assert result["answer"] == (
        "RAG combines retrieval and generation."
    )

    assert result["sources"] == []

    assert result["validation_status"] == (
        "passed_general_knowledge"
    )

    mock_general.assert_called_once_with(
        "What is Retrieval-Augmented Generation?"
    )

    mock_retrieve.assert_not_called()

    print("PASS: LangGraph general question routing")



if __name__ == "__main__":
    main()
