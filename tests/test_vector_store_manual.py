
from ingestion.document_loader import load_document
from ingestion.text_splitter import split_documents
from retrieval.vector_store import create_vector_store, search_documents
from app.config import CHROMA_DB_DIR

def main():
    print("Loading sample document...")
    documents = load_document(
        "data/sample_documents/sample.txt"
    )

    chunks = split_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20,
    )

    print(f"Chunks prepared: {len(chunks)}")

    print("Creating vector store and generating embeddings...")
    store = create_vector_store(
        chunks,
        persist_directory=CHROMA_DB_DIR,
    )

    question = "How can employees request annual leave?"

    print(f"\nSearching for: {question}")
    results = search_documents(store, question, k=3)

    print("\nRetrieved results:")
    for index, document in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Text:", document.page_content)
        print("Source:", document.metadata.get("file_name"))
        print("Chunk:", document.metadata.get("chunk_index"))

if __name__ == "__main__":
    main()