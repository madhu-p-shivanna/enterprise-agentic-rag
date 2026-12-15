
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from app.llm_factory import get_groq_llm
from app.config import CHROMA_DB_DIR

from agents.intent_router import (
    classify_intent,
    classify_intent_async,
)

from agents.general_knowledge import (
    answer_general_question,
    answer_general_question_async,
)

from retrieval.vector_store import create_vector_store, search_documents
from tools.calculator_tool import calculator_tool
from tools.expression_extractor import extract_expression


class RAGState(TypedDict):
    question: str
    intent: str
    documents: list[Document]
    answer: str
    sources: list[str]
    validation_status: str


def classify_question(state: RAGState) -> dict:
    """Classify the question synchronously."""

    question = state["question"]

    intent = classify_intent(question)

    print(f"Detected question intent: {intent}")

    return {"intent": intent}


async def classify_question_async(state: RAGState) -> dict:
    """Classify the question asynchronously."""

    question = state["question"]

    intent = await classify_intent_async(question)

    print(f"Detected question intent: {intent}")

    return {"intent": intent}


def route_after_classification(
    state: RAGState,
) -> Literal["retrieve", "general_knowledge", "calculator"]:
    """Choose the workflow based on classified intent."""

    intent = state.get("intent", "")

    if intent == "document_search":
        return "retrieve"

    if intent == "general_question":
        return "general_knowledge"

    if intent == "calculator":
        return "calculator"

    raise ValueError(f"Unsupported intent: {intent}")


def generate_general_answer(state: RAGState) -> dict:
    """Generate a general knowledge answer synchronously."""

    question = state["question"]

    answer = answer_general_question(question)

    return {
        "answer": answer,
        "sources": [],
    }


async def generate_general_answer_async(
    state: RAGState,
) -> dict:
    """Generate a general knowledge answer asynchronously."""

    question = state["question"]

    answer = await answer_general_question_async(question)

    return {
        "answer": answer,
        "sources": [],
    }


def execute_calculator(state: RAGState) -> dict:
    """Execute the safe calculator through its LangChain tool."""

    try:
        expression = extract_expression(state["question"])

        result = calculator_tool.invoke(
            {"expression": expression}
        )

        return {
            "answer": str(result),
            "sources": [],
        }

    except ValueError as error:
        return {
            "answer": f"Calculator error: {error}",
            "sources": [],
        }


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


def build_rag_prompt(
    state: RAGState,
) -> tuple[str, list[str]]:
    """Build the shared RAG prompt and source references."""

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

    return prompt, sources


def generate_answer(state: RAGState) -> dict:
    """Generate a RAG answer synchronously."""

    prompt, sources = build_rag_prompt(state)

    llm = get_groq_llm()

    response = llm.invoke(prompt)

    return {
        "answer": str(response.content),
        "sources": sources,
    }


async def generate_answer_async(state: RAGState) -> dict:
    """Generate a RAG answer asynchronously."""

    prompt, sources = build_rag_prompt(state)

    llm = get_groq_llm()

    response = await llm.ainvoke(prompt)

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
    """Validate responses according to the question intent."""

    answer = state.get("answer", "").strip()
    sources = state.get("sources", [])
    intent = state.get("intent", "")

    if not answer:
        return {
            "answer": "I couldn't generate an answer. Please try again.",
            "validation_status": "failed_empty_answer",
        }

    if intent == "calculator":
        return {
            "validation_status": (
                "calculator_error"
                if answer.startswith("Calculator error:")
                else "passed_calculator"
            )
        }

    if intent == "general_question":
        return {
            "validation_status": "passed_general_knowledge"
        }

    if intent == "document_search" and not sources:
        return {
            "validation_status": "warning_no_sources"
        }

    return {
        "validation_status": "passed_basic_checks"
    }


def build_rag_graph():
    """Build a synchronous and asynchronous LangGraph workflow."""

    workflow = StateGraph(RAGState)

    workflow.add_node(
        "classify",
        RunnableLambda(
            func=classify_question,
            afunc=classify_question_async,
        ),
    )

    workflow.add_node(
        "general_knowledge",
        RunnableLambda(
            func=generate_general_answer,
            afunc=generate_general_answer_async,
        ),
    )

    workflow.add_node(
        "generate",
        RunnableLambda(
            func=generate_answer,
            afunc=generate_answer_async,
        ),
    )

    workflow.add_node("calculator", execute_calculator)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("fallback", fallback_answer)
    workflow.add_node("validate", validate_response)

    workflow.add_edge(START, "classify")

    workflow.add_conditional_edges(
        "classify",
        route_after_classification,
        {
            "retrieve": "retrieve",
            "general_knowledge": "general_knowledge",
            "calculator": "calculator",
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
    workflow.add_edge("general_knowledge", "validate")
    workflow.add_edge("calculator", "validate")
    workflow.add_edge("fallback", "validate")
    workflow.add_edge("validate", END)

    return workflow.compile()


rag_graph = build_rag_graph()