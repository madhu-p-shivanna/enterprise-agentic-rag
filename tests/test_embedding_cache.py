
from retrieval.vector_store import (
    LocalEmbeddings,
)


def main():
    print("\nTEST 1: Initialize first embedding instance")
    embeddings_1 = LocalEmbeddings()

    print("\nTEST 2: Initialize second embedding instance")
    embeddings_2 = LocalEmbeddings()

    print("\nTEST 3: Check whether the model is reused")

    assert embeddings_1.model is embeddings_2.model

    print("SUCCESS: Both instances share the same model.")

    print("\nTEST 4: Generate an embedding")

    vector = embeddings_1.embed_query(
        "How can employees request annual leave?"
    )

    print("Embedding dimensions:", len(vector))

    assert len(vector) == 384

    print("\nALL EMBEDDING CACHE TESTS PASSED!")


if __name__ == "__main__":
    main()
