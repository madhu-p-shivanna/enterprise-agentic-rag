
"""Streamlit application for Enterprise Agentic RAG."""

import logging

import streamlit as st

from graph.rag_graph import rag_graph

from guardrails.input_guardrails import (
    InputGuardrailError,
    validate_question,
)

from guardrails.prompt_guardrails import (
    PromptInjectionError,
    validate_prompt_injection,
)

from guardrails.output_guardrails import (
    OutputGuardrailError,
    SENSITIVE_OUTPUT_MESSAGE,
    OUTPUT_SECURITY_ERROR_MESSAGE,
    validate_output,
    validate_response_output,
)

from ingestion.upload_processor import process_uploaded_files

from retrieval.vector_store import (
    create_vector_store,
    list_indexed_documents,
    delete_indexed_document,
)


logger = logging.getLogger(__name__)


# Security response messages

INVALID_INPUT_MESSAGE = (
    "Question failed input security validation."
)

PROMPT_INJECTION_MESSAGE = (
    "Question contains potentially unsafe instructions."
)

SENSITIVE_INPUT_MESSAGE = (
    "Question may contain sensitive information."
)

QUESTION_PROCESSING_ERROR_MESSAGE = (
    "Unable to generate an answer. "
    "Please try again."
)


SECURITY_FAILURE_STATUSES = {
    "failed_input_security",
    "failed_output_security",
}


ALLOWED_RESPONSE_INTENTS = {
    "document_search",
    "general_question",
    "calculator",
}


ALLOWED_RESPONSE_STATUSES = {
    "passed_basic_checks",
    "passed_general_knowledge",
    "passed_calculator",
    "calculator_error",
    "warning_no_sources",
    "failed_empty_answer",
}


# Page configuration

st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
)


# Application title

st.title("🤖 Enterprise Agentic RAG")
st.caption("AI-powered enterprise document question answering")


# Sidebar

with st.sidebar:

    st.header("Document Management")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files:

        st.info(f"{len(uploaded_files)} document(s) selected.")

        if st.button("Process Documents", type="primary"):

            with st.spinner(
                "Processing and indexing documents..."
            ):

                try:

                    file_count, chunk_count = process_uploaded_files(
                        uploaded_files
                    )

                    skipped_count = len(uploaded_files) - file_count

                    if file_count > 0:

                        st.success(
                            f"Successfully indexed "
                            f"{file_count} new document(s) "
                            f"with {chunk_count} chunks."
                        )

                    if skipped_count > 0:

                        st.info(
                            f"{skipped_count} document(s) "
                            "were not indexed. "
                            "They may already exist in the knowledge base "
                            "or contain no extractable content."
                        )

                except Exception as error:

                    logger.error(
                        "Document processing failed. Error type: %s",
                        type(error).__name__,
                    )

                    st.error(
                        "Document processing failed. "
                        "Please try again."
                    )

    st.divider()

    st.subheader("Manage Indexed Documents")

    try:

        store = create_vector_store(documents=[])

        indexed_documents = list_indexed_documents(store)

        if indexed_documents:

            selected_document = st.selectbox(
                "Select a document",
                indexed_documents,
            )

            st.warning(
                "Deleting a document permanently removes "
                "all indexed chunks with this filename."
            )

            confirm_delete = st.checkbox(
                "I confirm that I want to delete this document",
                key=f"confirm_delete_{selected_document}",
            )

            if st.button(
                "Delete Selected Document",
                disabled=not confirm_delete,
            ):

                deleted_count = delete_indexed_document(
                    store,
                    selected_document,
                )

                st.success(
                    f"Deleted {selected_document} "
                    f"({deleted_count} chunks removed)."
                )

                st.rerun()

        else:

            st.info("No indexed documents available.")

    except Exception as error:

        logger.error(
            "Document management failed. Error type: %s",
            type(error).__name__,
        )

        st.error(
            "Unable to manage indexed documents. "
            "Please try again."
        )


# Main chat interface

st.subheader("Chat with your documents")

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            st.caption(
                "Sources: " + ", ".join(message["sources"])
            )


# User question

question = st.chat_input(
    "Ask a question about your documents..."
)


if question is not None:

    # -----------------------------------------
    # Layer 1: Basic input validation
    # -----------------------------------------

    try:

        normalized_question = validate_question(question)

        # -----------------------------------------
        # Layer 2: Sensitive input screening
        # -----------------------------------------

        validate_output(normalized_question)

        # -----------------------------------------
        # Layer 3: Prompt injection screening
        # -----------------------------------------

        validate_prompt_injection(normalized_question)

    except InputGuardrailError as error:

        logger.warning(
            "Question rejected by Streamlit input guardrail."
        )

        st.warning(f"Input rejected: {error}")

    except OutputGuardrailError as error:

        if str(error) == SENSITIVE_OUTPUT_MESSAGE:

            logger.warning(
                "Question rejected by Streamlit "
                "sensitive input screening."
            )

            st.warning(SENSITIVE_INPUT_MESSAGE)

        else:

            logger.warning(
                "Streamlit input security validation failed."
            )

            st.error(OUTPUT_SECURITY_ERROR_MESSAGE)

    except PromptInjectionError:

        logger.warning(
            "Question rejected by Streamlit "
            "prompt security guardrail."
        )

        st.warning(PROMPT_INJECTION_MESSAGE)

    except Exception as error:

        logger.error(
            "Streamlit security validation failed. Error type: %s",
            type(error).__name__,
        )

        st.error(OUTPUT_SECURITY_ERROR_MESSAGE)

    else:

        # -----------------------------------------
        # Layer 4: Secure LangGraph execution
        # -----------------------------------------

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                result = rag_graph.invoke(
                    {
                        "question": normalized_question,
                        "documents": [],
                        "answer": "",
                        "sources": [],
                        "validation_status": "",
                    }
                )

            if not isinstance(result, dict):

                raise TypeError("Invalid graph response.")

            validation_status = result.get(
                "validation_status"
            )

            if not isinstance(validation_status, str):

                raise TypeError("Invalid validation status.")

            # -----------------------------------------
            # Layer 5: Graph security status handling
            # -----------------------------------------

            if validation_status == "blocked_sensitive_input":

                logger.warning(
                    "Question rejected by LangGraph "
                    "sensitive input screening."
                )

                st.warning(SENSITIVE_INPUT_MESSAGE)

            elif validation_status in SECURITY_FAILURE_STATUSES:

                logger.warning(
                    "LangGraph reported a "
                    "security validation failure."
                )

                st.error(OUTPUT_SECURITY_ERROR_MESSAGE)

            elif validation_status == "blocked_sensitive_output":

                logger.warning(
                    "LangGraph response withheld "
                    "by security policy."
                )

                st.warning(SENSITIVE_OUTPUT_MESSAGE)

            elif validation_status == "blocked_prompt_injection":

                logger.warning(
                    "Question rejected by "
                    "LangGraph prompt security guardrail."
                )

                st.warning(PROMPT_INJECTION_MESSAGE)

            elif (
                validation_status == "blocked_invalid_input"
                or result.get("input_allowed") is False
                or result.get("intent") == "blocked"
            ):

                logger.warning(
                    "Question rejected by "
                    "LangGraph input security guardrail."
                )

                st.warning(INVALID_INPUT_MESSAGE)

            else:

                # -----------------------------------------
                # Layer 6: Independent output screening
                # -----------------------------------------

                response_question = result.get(
                    "question",
                    normalized_question,
                )

                response_intent = result["intent"]

                answer = result["answer"]

                sources = result["sources"]

                # Validate both the displayed question
                # and the question returned by LangGraph.

                validate_output(normalized_question)

                validate_output(response_question)

                validate_output(response_intent)

                validate_output(validation_status)

                validated_answer, validated_sources = (
                    validate_response_output(
                        answer,
                        sources,
                    )
                )

                if response_intent not in ALLOWED_RESPONSE_INTENTS:

                    raise ValueError(
                        "Unexpected response intent."
                    )

                if validation_status not in ALLOWED_RESPONSE_STATUSES:

                    raise ValueError(
                        "Unexpected validation status."
                    )

                # -----------------------------------------
                # Layer 7: Render accepted chat messages
                # -----------------------------------------

                with st.chat_message("user"):

                    st.markdown(normalized_question)

                with st.chat_message("assistant"):

                    st.markdown(validated_answer)

                    if validated_sources:

                        st.caption(
                            "Sources: "
                            + ", ".join(validated_sources)
                        )

                # -----------------------------------------
                # Layer 8: Store accepted chat messages
                # -----------------------------------------

                st.session_state.messages.extend(
                    [
                        {
                            "role": "user",
                            "content": normalized_question,
                        },
                        {
                            "role": "assistant",
                            "content": validated_answer,
                            "sources": validated_sources,
                        },
                    ]
                )

        except OutputGuardrailError as error:

            if str(error) == SENSITIVE_OUTPUT_MESSAGE:

                logger.warning(
                    "Response blocked by Streamlit "
                    "output security guardrail."
                )

                st.warning(SENSITIVE_OUTPUT_MESSAGE)

            else:

                logger.warning(
                    "Malformed response rejected by "
                    "Streamlit output guardrail."
                )

                st.error(OUTPUT_SECURITY_ERROR_MESSAGE)

        except Exception as error:

            logger.error(
                "Question processing failed. Error type: %s",
                type(error).__name__,
            )

            st.error(QUESTION_PROCESSING_ERROR_MESSAGE)
