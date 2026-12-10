
from tempfile import TemporaryDirectory

from langchain_core.documents import Document

from retrieval.vector_store import (
    create_vector_store,
    list_indexed_documents,
    delete_indexed_document,
)


def main():
    print("\n========== DOCUMENT DELETION TEST ==========")

    # Use an isolated temporary ChromaDB database.
    # This will NOT modify the main project database.
    with TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:

        print("\nTEST 1: Create and index a document")

        documents = [
            Document(
                page_content=(
                    "Employees receive 20 days of annual leave."
                ),
                metadata={
                    "file_name": "test_policy.txt",
                    "source": "test_policy.txt",
                },
            ),
            Document(
                page_content=(
                    "Employees must request leave through HR."
                ),
                metadata={
                    "file_name": "test_policy.txt",
                    "source": "test_policy.txt",
                },
            ),
        ]

        store = create_vector_store(
            documents=documents,
            persist_directory=temp_dir,
        )

        filenames = list_indexed_documents(store)
        print("Indexed documents:", filenames)

        assert "test_policy.txt" in filenames

        print("\nTEST 2: Delete the indexed document")

        deleted_count = delete_indexed_document(
            store,
            "test_policy.txt",
        )

        print("Chunks deleted:", deleted_count)

        assert deleted_count == 2, (
            "Expected exactly 2 chunks to be deleted."
        )

        print("\nTEST 3: Verify document was removed")

        remaining = list_indexed_documents(store)
        print("Remaining documents:", remaining)

        assert "test_policy.txt" not in remaining

        print("\nTEST 4: Delete the same document again")

        deleted_again = delete_indexed_document(
            store,
            "test_policy.txt",
        )

        print("Chunks deleted on second attempt:", deleted_again)

        assert deleted_again == 0

        print("\nSUCCESS: All document deletion tests passed!")


if __name__ == "__main__":
    main()
