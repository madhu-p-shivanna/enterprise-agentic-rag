
from graph.rag_graph import rag_graph


def main():
    question = "How can employees request annual leave?"

    initial_state = {
        "question": question,
        "documents": [],
        "answer": "",
        "sources": [],
        "validation_status": "",
    }

    print("=" * 60)
    print("ENTERPRISE AGENTIC RAG - LANGGRAPH TEST")
    print("=" * 60)
    print(f"\nQuestion: {question}")
    print("\nRunning LangGraph workflow...")

    result = rag_graph.invoke(initial_state)

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(f"- {source}")

    print("\nVALIDATION:")
    print(result["validation_status"])

    print("\nLANGGRAPH TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()