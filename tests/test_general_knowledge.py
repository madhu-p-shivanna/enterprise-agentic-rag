"""Unit tests for the general knowledge agent."""

from unittest.mock import MagicMock, patch

from agents.general_knowledge import answer_general_question


def test_valid_question():
    """Verify that the agent returns an LLM-generated answer."""

    with patch("agents.general_knowledge.get_groq_llm") as mock_groq:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = (
            "RAG combines retrieval with language generation."
        )
        mock_groq.return_value = mock_llm

        answer = answer_general_question(
            "What is Retrieval-Augmented Generation?"
        )

        assert "retrieval" in answer.lower()
        mock_llm.invoke.assert_called_once()

    print("PASS: General knowledge answer generation")


def test_empty_question():
    """Verify that empty questions are rejected."""

    try:
        answer_general_question("   ")
    except ValueError as error:
        assert "empty" in str(error).lower()
        print("PASS: Empty question validation")
    else:
        raise AssertionError("Expected ValueError for empty question")


def test_empty_llm_response():
    """Verify that empty model responses are rejected."""

    with patch("agents.general_knowledge.get_groq_llm") as mock_groq:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = ""
        mock_groq.return_value = mock_llm

        try:
            answer_general_question("Explain Python decorators.")
        except ValueError as error:
            assert "empty answer" in str(error).lower()
            print("PASS: Empty LLM response validation")
        else:
            raise AssertionError("Expected ValueError for empty LLM response")


def main():
    test_valid_question()
    test_empty_question()
    test_empty_llm_response()

    print("\nAll general knowledge agent tests passed!")


if __name__ == "__main__":
    main()