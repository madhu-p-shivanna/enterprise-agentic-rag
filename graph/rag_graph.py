
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from app.config import GROQ_API_KEY, GROQ_MODEL, CHROMA_DB_DIR
from agents.intent_router import classify_intent
from retrieval.vector_store import create_vector_store, search_documents


class RAGState(TypedDict):
    question: str
    intent: str
    documents: list[Document]
    answer: str
    sources: list[str]
    validation_status: str


def classify_question(state: RAGState) -> dict:
    """Classify the question before selecting a workflow."""

    question = state["question"]

    intent = classify_intent(question)

    print(f"Detected question intent: {intent}")

    return {"intent": intent}


def route_after_classification(
    state: RAGState,
) -> Literal["retrieve", "fallback"]:
    """Choose the workflow based on classified intent."""

    intent = state.get("intent", "")

    if intent == "document_search":
        return "retrieve"

    if intent == "general_question":
        return "fallback"

    raise ValueError(f"Unsupported intent: {intent}")


def retrieve_documents(state: RAGState) -> dict:
    """Retrieve documents and reject weak semantic matches."""

    store = create_vector_store(
        documents=[],
        persist_directory=CHROMA_DB_DIR,
    )

    results = store.similarity_search_with_relevance_scores(
        state["question"],
        k=3,
    )

    relevance_threshold = 0.50

    relevant_documents = [
        document
        for document, score in results
        if score >= relevance_threshold
    ]

    print(f"Retrieved {len(results)} candidate documents.")
    print(f"Accepted {len(relevant_documents)} relevant documents.")

    return {"documents": relevant_documents}


def route_after_retrieval(
    state: RAGState,
) -> Literal["generate", "fallback"]:
    """Choose the next node based on retrieval results."""

    if state.get("documents"):
        return "generate"

    return "fallback"


def generate_answer(state: RAGState) -> dict:
    """Generate an answer using Groq and retrieved context."""

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    documents = state["documents"]

    context_parts = []
    sources = []

    for document in documents:
        file_name = document.metadata.get("file_name", "Unknown")
        page = document.metadata.get("page")

        source = file_name
        if page is not None:
            source += f", page {page}"

        context_parts.append(
            f"[Source: {source}]\n{document.page_content}"
        )

        if source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)

    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
        max_retries=2,
    )

    prompt = f"""
You are an enterprise knowledge assistant.

Answer using ONLY the supplied context.
Do not invent facts or policies.
If the context does not contain enough information,
say that the available documents do not provide enough information.
Keep the answer concise and mention source filenames.

CONTEXT:
{context}

QUESTION:
{state["question"]}

ANSWER:
"""

    response = llm.invoke(prompt)

    return {
        "answer": str(response.content),
        "sources": sources,
    }



def fallback_answer(state: RAGState) -> dict:
    """Return an appropriate fallback based on question intent."""

    intent = state.get("intent", "document_search")

    if intent == "general_question":
        return {
            "answer": (
                "This question does not require company documents. "
                "General knowledge answering is not enabled yet. "
                "Please ask a question about your uploaded documents."
            ),
            "sources": [],
        }

    return {
        "answer": (
            "I couldn't find relevant documents to answer this question. "
            "Please add the appropriate document or try another question."
        ),
        "sources": [],
    }



def validate_response(state: RAGState) -> dict:
    """Perform basic completeness checks on the response."""

    answer = state.get("answer", "").strip()
    sources = state.get("sources", [])

    if not answer:
        return {
            "answer": "I couldn't generate an answer. Please try again.",
            "validation_status": "failed_empty_answer",
        }

    if not sources:
        return {"validation_status": "warning_no_sources"}

    return {"validation_status": "passed_basic_checks"}


def build_rag_graph():
    """Build the conditional LangGraph workflow."""

    workflow = StateGraph(RAGState)
    workflow.add_node("classify", classify_question)

    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("fallback", fallback_answer)
    workflow.add_node("validate", validate_response)

   
    workflow.add_edge(START, "classify")

    workflow.add_conditional_edges(
        "classify",
        route_after_classification,
        {
            "retrieve": "retrieve",
            "fallback": "fallback",
        },
    )


    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "generate": "generate",
            "fallback": "fallback",
        },
    )

    workflow.add_edge("generate", "validate")
    workflow.add_edge("fallback", "validate")
    workflow.add_edge("validate", END)

    return workflow.compile()


rag_graph = build_rag_graph()