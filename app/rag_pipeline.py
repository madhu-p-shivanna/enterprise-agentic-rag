
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL, CHROMA_DB_DIR
from retrieval.vector_store import create_vector_store, search_documents


def answer_question(
    question: str,
    k: int = 3,
) -> dict:
    """Answer a question using retrieved documents and Groq."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing from the project-root .env file."
        )

    # Open the existing persistent ChromaDB collection.
    # No new documents are added here.
    store = create_vector_store(
        documents=[],
        persist_directory=CHROMA_DB_DIR,
    )

    # Retrieve relevant document chunks.
    retrieved_docs = search_documents(
        store=store,
        query=question,
        k=k,
    )

    if not retrieved_docs:
        return {
            "question": question,
            "answer": (
                "I couldn't find relevant information in the "
                "available documents."
            ),
            "sources": [],
        }

    # Include source metadata alongside each retrieved chunk.
    context_parts = []
    sources = []

    for doc in retrieved_docs:
        file_name = doc.metadata.get("file_name", "Unknown")
        page = doc.metadata.get("page")

        source_label = f"{file_name}"
        if page is not None:
            source_label += f", page {page}"

        context_parts.append(
            f"[Source: {source_label}]\n{doc.page_content}"
        )

        if source_label not in sources:
            sources.append(source_label)

    context = "\n\n".join(context_parts)

    # Initialize the Groq chat model.
    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
        max_retries=2,
    )

    prompt = f"""
You are an enterprise knowledge assistant.

Answer the question using ONLY the supplied context.
Do not invent policies or facts.
If the context does not contain the answer, say that the
available documents do not provide enough information.
Keep the answer clear and concise.
Mention the source filename when appropriate.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = llm.invoke(prompt)

    return {
        "question": question,
        "answer": response.content,
        "sources": sources,
    }