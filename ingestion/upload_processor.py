
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from ingestion.document_loader import load_document
from ingestion.text_splitter import split_documents
from retrieval.vector_store import create_vector_store


def calculate_file_hash(file_bytes: bytes) -> str:
    """Generate a SHA-256 fingerprint for file contents."""
    return hashlib.sha256(file_bytes).hexdigest()


def process_uploaded_files(uploaded_files):
    """Index new documents and skip duplicate uploads."""

    if not uploaded_files:
        return 0, 0

    store = create_vector_store(documents=[])

    indexed_files = 0
    indexed_chunks = 0
    processed_hashes = set()

    with TemporaryDirectory() as temp_dir:
        temp_folder = Path(temp_dir)

        for uploaded_file in uploaded_files:
            file_name = Path(uploaded_file.name).name
            file_bytes = uploaded_file.getvalue()

            # Step 1: Calculate the file fingerprint.
            file_hash = calculate_file_hash(file_bytes)

            # Step 2: Check persistent ChromaDB for this hash.
            existing = store.get(
                where={"file_hash": file_hash},
                limit=1
            )

            # Step 3: Skip duplicate documents.
            if existing["ids"] or file_hash in processed_hashes:
                print(f"Skipping duplicate: {file_name}")
                continue

            # Step 4: Save the new document temporarily.
            file_path = temp_folder / file_name
            file_path.write_bytes(file_bytes)

            # Step 5: Load the document.
            documents = load_document(file_path)

            if not documents:
                continue

            for document in documents:
                document.metadata["source"] = file_name
                document.metadata["file_name"] = file_name
                document.metadata["file_hash"] = file_hash

            # Step 6: Split into searchable chunks.
            chunks = split_documents(documents)

            if not chunks:
                continue

            # Step 7: Store chunks and embeddings in ChromaDB.
            store.add_documents(chunks)

            processed_hashes.add(file_hash)
            indexed_files += 1
            indexed_chunks += len(chunks)

            print(f"Indexed: {file_name} ({len(chunks)} chunks)")

    return indexed_files, indexed_chunks
