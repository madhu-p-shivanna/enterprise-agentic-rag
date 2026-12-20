
"""Secure synchronous and asynchronous enterprise RAG workflow."""

import logging

from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from app.config import CHROMA_DB_DIR

from guardrails.input_guardrails import (
    validate_question,
    InputGuardrailError,
)

from guardrails.prompt_guardrails import (
    validate_prompt_injection,
    PromptInjectionError,
)

from guardrails.document_guardrails import (
    filter_safe_documents,
)

from guardrails.output_guardrails import (
    OutputGuardrailError,
    SENSITIVE_OUTPUT_MESSAGE,
    OUTPUT_SECURITY_ERROR_MESSAGE,
    validate_output,
    validate_response_output,
)

from agents.intent_router import (
    classify_intent,
    classify_intent_async,
)

from agents.general_knowledge import (
    answer_general_question,
    answer_general_question_async,
)

from agents.rag_answer import (
    build_rag_messages,
    answer_rag_question,
    answer_rag_question_async,
)

from retrieval.vector_store import create_vector_store

from tools.calculator_tool import calculator_tool

from tools.expression_extractor import extract_expression


logger = logging.getLogger(__name__)


class RAGState(TypedDict):

    question: str
    intent: str
    documents: list[Document]
    answer: str
    sources: list[str]
    validation_status: str
    input_allowed: bool


def validate_input(state: RAGState) -> dict:
    """Validate user input before invoking any LLM."""

    try:

        question = validate_question(
            state.get("question")
        )

    except InputGuardrailError as error:

        return {
            "question": "",
            "input_allowed": False,
            "intent": "blocked",
            "documents": [],
            "answer": f"Input rejected: {error}",
            "sources": [],
            "validation_status": "blocked_invalid_input",
        }

    try:

        validate_output(question)

    except OutputGuardrailError:

        logger.warning(
            "Question rejected by sensitive input screening."
        )

        return {
            "question": "",
            "input_allowed": False,
            "intent": "blocked",
            "documents": [],
            "answer": (
                "Input rejected: Question may contain "
                "sensitive information."
            ),
            "sources": [],
            "validation_status": "blocked_sensitive_input",
        }

    except Exception as error:

        logger.error(
            "Sensitive input screening failed. Error type: %s",
            type(error).__name__,
        )

        return {
            "question": "",
            "input_allowed": False,
            "intent": "blocked",
            "documents": [],
            "answer": OUTPUT_SECURITY_ERROR_MESSAGE,
            "sources": [],
            "validation_status": "failed_input_security",
        }

    return {
        "question": question,
        "input_allowed": True,
    }


def route_after_input_validation(
    state: RAGState,
) -> Literal["prompt_guardrail", "blocked"]:
    """Continue only when input validation succeeds."""

    if state.get("input_allowed", False):

        return "prompt_guardrail"

    return "blocked"


def validate_prompt_security(state: RAGState) -> dict:
    """Reject suspected prompt injection before LLM execution."""

    try:

        question = validate_prompt_injection(
            state["question"]
        )

        return {
            "question": question,
            "input_allowed": True,
        }

    except PromptInjectionError:

        return {
            "question": "",
            "input_allowed": False,
            "intent": "blocked",
            "documents": [],
            "answer": (
                "Input rejected: "
                "Input contains potentially unsafe instructions."
            ),
            "sources": [],
            "validation_status": "blocked_prompt_injection",
        }


def route_after_prompt_validation(
    state: RAGState,
) -> Literal["classify", "blocked"]:
    """Continue only when prompt security validation succeeds."""

    if state.get("input_allowed", False):

        return "classify"

    return "blocked"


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

    raise ValueError("Unsupported question intent.")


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

    answer = await answer_general_question_async(
        question
    )

    return {
        "answer": answer,
        "sources": [],
    }


def execute_calculator(state: RAGState) -> dict:
    """Execute the safe calculator through its LangChain tool."""

    try:

        expression = extract_expression(
            state["question"]
        )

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
    """Retrieve documents and apply relevance and security filtering."""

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

    screened_documents, rejected_count = filter_safe_documents(
        relevant_documents
    )

    safe_documents = []

    sensitive_rejected_count = 0

    for document in screened_documents:

        try:

            validate_output(document.page_content)

            validate_output(
                document.metadata.get(
                    "file_name",
                    "Unknown",
                )
            )

        except OutputGuardrailError:

            sensitive_rejected_count += 1

        except Exception as error:

            logger.error(
                "Document secret screening failed. Error type: %s",
                type(error).__name__,
            )

            sensitive_rejected_count += 1

        else:

            safe_documents.append(document)

    print(
        f"Retrieved {len(results)} candidate documents."
    )

    print(
        f"Accepted {len(relevant_documents)} "
        "relevant documents."
    )

    print(
        f"Rejected {rejected_count} document(s) "
        "during security screening."
    )

    print(
        f"Rejected {sensitive_rejected_count} document(s) "
        "during sensitive information screening."
    )

    print(
        f"Accepted {len(safe_documents)} "
        "security-screened documents."
    )

    return {
        "documents": safe_documents,
    }


def route_after_retrieval(
    state: RAGState,
) -> Literal["generate", "fallback"]:
    """Choose generation only when screened documents remain."""

    if state.get("documents"):

        return "generate"

    return "fallback"


def build_rag_prompt(
    state: RAGState,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Build hardened RAG messages and source references."""

    return build_rag_messages(
        question=state["question"],
        documents=state["documents"],
    )


def generate_answer(state: RAGState) -> dict:
    """Generate a secure RAG answer synchronously."""

    answer, sources = answer_rag_question(
        question=state["question"],
        documents=state["documents"],
    )

    return {
        "answer": answer,
        "sources": sources,
    }


async def generate_answer_async(state: RAGState) -> dict:
    """Generate a secure RAG answer asynchronously."""

    answer, sources = await answer_rag_question_async(
        question=state["question"],
        documents=state["documents"],
    )

    return {
        "answer": answer,
        "sources": sources,
    }


def fallback_answer(state: RAGState) -> dict:
    """Return an appropriate fallback based on question intent."""

    intent = state.get(
        "intent",
        "document_search",
    )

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

    raw_answer = state.get("answer", "")

    sources = state.get("sources", [])

    intent = state.get("intent", "")

    if not isinstance(raw_answer, str):

        return {
            "validation_status": "failed_output_security",
        }

    answer = raw_answer.strip()

    if not answer:

        return {
            "answer": (
                "I couldn't generate an answer. "
                "Please try again."
            ),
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


def build_blocked_output(
    validation_status: str,
    message: str,
) -> dict:
    """Build a sanitized final state for an unsafe response."""

    return {
        "question": "",
        "documents": [],
        "answer": message,
        "sources": [],
        "validation_status": validation_status,
    }


def validate_output_security(state: RAGState) -> dict:
    """Prevent sensitive information in the returned graph state."""

    try:

        if (
            state.get("validation_status")
            == "failed_output_security"
        ):

            return build_blocked_output(
                "failed_output_security",
                OUTPUT_SECURITY_ERROR_MESSAGE,
            )

        question = state.get("question", "")

        answer = state.get("answer")

        sources = state.get("sources")

        validate_output(question)

        validated_answer, validated_sources = (
            validate_response_output(
                answer,
                sources,
            )
        )

        documents = state.get("documents", [])

        if not isinstance(documents, list):

            raise TypeError(
                "Invalid document collection."
            )

        for document in documents:

            if not isinstance(document, Document):

                raise TypeError(
                    "Invalid document type."
                )

            validate_output(document.page_content)

            if not isinstance(document.metadata, dict):

                raise TypeError(
                    "Invalid document metadata."
                )

            validate_output(
                document.metadata.get(
                    "file_name",
                    "Unknown",
                )
            )

            # Check additional metadata before returning
            # documents to callers such as the evaluator.

            validate_output(str(document.metadata))

        return {
            "answer": validated_answer,
            "sources": validated_sources,
        }

    except OutputGuardrailError as error:

        if str(error) == SENSITIVE_OUTPUT_MESSAGE:

            logger.warning(
                "Response blocked by output security guardrail."
            )

            return build_blocked_output(
                "blocked_sensitive_output",
                SENSITIVE_OUTPUT_MESSAGE,
            )

        logger.warning(
            "Malformed response rejected by output guardrail."
        )

        return build_blocked_output(
            "failed_output_security",
            OUTPUT_SECURITY_ERROR_MESSAGE,
        )

    except Exception as error:

        logger.error(
            "Output security validation failed. Error type: %s",
            type(error).__name__,
        )

        return build_blocked_output(
            "failed_output_security",
            OUTPUT_SECURITY_ERROR_MESSAGE,
        )


def build_rag_graph():
    """Build a synchronous and asynchronous LangGraph workflow."""

    workflow = StateGraph(RAGState)

    workflow.add_node(
        "input_guardrail",
        validate_input,
    )

    workflow.add_node(
        "prompt_guardrail",
        validate_prompt_security,
    )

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

    workflow.add_node(
        "calculator",
        execute_calculator,
    )

    workflow.add_node(
        "retrieve",
        retrieve_documents,
    )

    workflow.add_node(
        "fallback",
        fallback_answer,
    )

    workflow.add_node(
        "validate",
        validate_response,
    )

    workflow.add_node(
        "output_guardrail",
        validate_output_security,
    )

    workflow.add_edge(
        START,
        "input_guardrail",
    )

    workflow.add_conditional_edges(
        "input_guardrail",
        route_after_input_validation,
        {
            "prompt_guardrail": "prompt_guardrail",
            "blocked": END,
        },
    )

    workflow.add_conditional_edges(
        "prompt_guardrail",
        route_after_prompt_validation,
        {
            "classify": "classify",
            "blocked": END,
        },
    )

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

    workflow.add_edge("validate", "output_guardrail")

    workflow.add_edge("output_guardrail", END)

    return workflow.compile()


rag_graph = build_rag_graph()
