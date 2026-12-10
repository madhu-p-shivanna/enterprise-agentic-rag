
import streamlit as st
from graph.rag_graph import rag_graph
from ingestion.upload_processor import process_uploaded_files
from retrieval.vector_store import (
    create_vector_store,
    list_indexed_documents,
    delete_indexed_document,
)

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
            with st.spinner("Processing and indexing documents..."):
                try:
                    
                    file_count, chunk_count = process_uploaded_files(
                        uploaded_files
                    )

                    skipped_count = len(uploaded_files) - file_count

                    if file_count > 0:
                        st.success(
                            f"Successfully indexed {file_count} new document(s) "
                            f"with {chunk_count} chunks."
                        )

                    if skipped_count > 0:
                        st.info(
                            f"{skipped_count} document(s) were not indexed. "
                            "They may already exist in the knowledge base "
                            "or contain no extractable content."
                        )


                except Exception as error:
                    st.error("Document processing failed.")
                    st.exception(error)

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
        st.error("Unable to manage indexed documents.")
        st.exception(error)

# Main chat interface
st.subheader("Chat with your documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User question
question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                result = rag_graph.invoke({
                    "question": question,
                    "documents": [],
                    "answer": "",
                    "sources": [],
                    "validation_status": "",
                })

                answer = result["answer"]
                sources = result.get("sources", [])

                st.markdown(answer)

                if sources:
                    st.caption(
                        "Sources: " + ", ".join(sources)
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as error:
                st.error(f"Unable to generate an answer: {error}")

