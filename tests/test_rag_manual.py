
from app.rag_pipeline import answer_question


def main():
    question = "How can employees request annual leave?"

    print("=" * 60)
    print("ENTERPRISE AGENTIC RAG - MANUAL TEST")
    print("=" * 60)
    print(f"\nQuestion: {question}")
    print("\nGenerating answer using retrieved documents and Groq...")

    result = answer_question(question)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(f"- {source}")

    print("\n" + "=" * 60)
    print("RAG TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()