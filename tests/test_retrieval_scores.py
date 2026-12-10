
from app.config import CHROMA_DB_DIR
from retrieval.vector_store import create_vector_store


def main():
    store = create_vector_store(
        documents=[],
        persist_directory=CHROMA_DB_DIR,
    )

    questions = [
        "How can employees request annual leave?",
        "What is the company maternity leave allowance?",
    ]

    for question in questions:
        print("\n" + "=" * 60)
        print("Question:", question)

        results = store.similarity_search_with_relevance_scores(
            question,
            k=3,
        )

        for index, (document, score) in enumerate(results, start=1):
            print(f"\nResult {index}")
            print(f"Relevance score: {score:.4f}")
            print(f"Text: {document.page_content}")
            print(f"Source: {document.metadata.get('file_name')}")

    print("\nScore comparison completed.")


if __name__ == "__main__":
    main()