
from pathlib import Path
from uuid import uuid4
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer

from app.config import CHROMA_DB_DIR


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> SentenceTransformer:
    """Load and cache the embedding model."""

    print(f"Loading embedding model: {model_name}")

    return SentenceTransformer(model_name)


class LocalEmbeddings(Embeddings):
    """Generate embeddings locally using a cached model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = get_embedding_model(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
        )

        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            text,
            normalize_embeddings=True,
        )

        return vector.tolist()


def distance_to_relevance_score(distance: float) -> float:
    """
    Convert squared L2 distance to a bounded relevance score.

    Assumes embeddings are L2-normalized.
    """
    similarity = 1.0 - (distance / 2.0)
    return max(0.0, min(1.0, similarity))


def create_vector_store(
    documents: list[Document],
    persist_directory: str | Path = CHROMA_DB_DIR,
) -> Chroma:
    """Create or open a persistent ChromaDB vector store."""

    embeddings = LocalEmbeddings()

    store = Chroma(
        collection_name="enterprise_knowledge",
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
        relevance_score_fn=distance_to_relevance_score,
    )

    if documents:
        ids = [str(uuid4()) for _ in documents]

        store.add_documents(
            documents=documents,
            ids=ids,
        )

    return store


def search_documents(
    store: Chroma,
    query: str,
    k: int = 3,
) -> list[Document]:
    """Find the most relevant document chunks."""

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    return store.similarity_search(query, k=k)


def list_indexed_documents(store: Chroma) -> list[str]:
    """Return unique filenames stored in ChromaDB."""

    results = store.get(include=["metadatas"])

    filenames = set()

    for metadata in results["metadatas"] or []:
        if metadata and metadata.get("file_name"):
            filenames.add(metadata["file_name"])

    return sorted(filenames)


def delete_indexed_document(
    store: Chroma,
    file_name: str,
) -> int:
    """Delete all indexed chunks matching a filename."""

    if not file_name or not file_name.strip():
        raise ValueError("Document filename cannot be empty.")

    # Find all ChromaDB records belonging to this filename.
    results = store.get(
        where={"file_name": file_name},
    )

    chunk_ids = results["ids"]

    if not chunk_ids:
        return 0

    # Delete records using their actual ChromaDB IDs.
    store.delete(ids=chunk_ids)

    return len(chunk_ids)

