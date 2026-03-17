"""
vector_store.py — Sub-wrapper over ChromaDB for vector storage.

ChromaDB is a vector database that:
    1. Stores vectors (embeddings) along with text and metadata
    2. Persists to disk (survives restarts)
    3. Allows cosine similarity search
    4. Supports metadata filtering

How does it work internally?
    ChromaDB maintains a "collection" (similar to a SQL table) where
    each entry has:
        - id: unique identifier (we use the chunk_id)
        - embedding: numerical vector
        - document: chunk text
        - metadata: metadata dictionary

    When searching, ChromaDB calculates the cosine distance between the
    query vector and all stored vectors, returning the N closest (top_k).

This module wraps ChromaDB to simplify:
    - Initialization with automatic persistence
    - Adding chunks with their embeddings
    - Searching for relevant chunks
    - Collection statistics
"""

from pathlib import Path
from typing import Any

from ..utils import get_logger, get_config

logger = get_logger(__name__)


class VectorStore:
    """
    Wrapper over ChromaDB for vector index management.

    The index is stored in artifacts/index/ and persists automatically.

    Example:
        store = VectorStore()
        store.add_documents(chunk_ids, texts, embeddings, metadatas)
        results = store.search(query_embedding, top_k=5)
    """

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
    ):
        """
        Initializes the vector store with ChromaDB.

        Args:
            persist_dir: Directory where ChromaDB saves data.
                         If None, read from config.
            collection_name: Collection name. If None, read from config.
        """
        try:
            import chromadb
        except ImportError:
            raise ImportError(
                "chromadb is not installed. Run: pip install chromadb"
            )

        try:
            config = get_config()
        except FileNotFoundError:
            config = {}

        # Configure paths
        if persist_dir is None:
            from ..utils.paths import get_project_root

            persist_dir = get_project_root() / config.get(
                "vector_store_path", "artifacts/index"
            )

        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name or config.get(
            "collection_name", "madi_docs"
        )

        # Initialize ChromaDB with persistence
        logger.info("Initializing ChromaDB at: %s", persist_dir)
        self._client = chromadb.PersistentClient(path=str(persist_dir))

        # Get or create the collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",  # Use cosine distance
                "description": "MADI RAG document chunks",
            },
        )

        logger.info(
            "Collection '%s' ready (%d documents)",
            self.collection_name,
            self._collection.count(),
        )

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """
        Adds documents (chunks) to the vector store.

        ChromaDB automatically manages persistence.
        If an id already exists, it is updated (upsert).

        Args:
            ids:         List of unique chunk_ids.
            documents:   List of texts for each chunk.
            embeddings:  List of embedding vectors.
            metadatas:   List of metadata dictionaries.

        Raises:
            ValueError: If the lists do not have the same length.
        """
        if not ids:
            logger.warning("No documents to add")
            return

        if not (len(ids) == len(documents) == len(embeddings) == len(metadatas)):
            raise ValueError(
                f"Inconsistent lengths: ids={len(ids)}, "
                f"docs={len(documents)}, embs={len(embeddings)}, "
                f"meta={len(metadatas)}"
            )

        # ChromaDB does not accept None values in metadata, sanitize
        clean_metadatas = [
            {k: v for k, v in m.items() if v is not None}
            for m in metadatas
        ]

        # Convert lists in metadata to strings (ChromaDB does not accept lists)
        for meta in clean_metadatas:
            for key, value in meta.items():
                if isinstance(value, list):
                    meta[key] = ", ".join(str(v) for v in value)

        logger.info("Adding %d chunks to vector store...", len(ids))

        # Use upsert to be able to re-run without duplicates
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=clean_metadatas,
        )

        logger.info(
            "Vector store updated. Total: %d documents",
            self._collection.count(),
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict | None = None,
    ) -> dict:
        """
        Searches for the most relevant chunks for a query embedding.

        Args:
            query_embedding: User's question vector.
            top_k: Number of results to return.
            where: Optional metadata filter.
                   Example: {"subject": "MachineLearning"}

        Returns:
            Dictionary with keys:
                - ids: List of chunk_ids
                - documents: List of texts
                - metadatas: List of metadatas
                - distances: List of distances (lower = more relevant)
        """
        query_params: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }

        if where:
            query_params["where"] = where

        results = self._collection.query(**query_params)

        # ChromaDB returns nested lists (by query), flatten
        return {
            "ids": results["ids"][0] if results["ids"] else [],
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
        }

    def count(self) -> int:
        """Returns the total number of chunks in the vector store."""
        return self._collection.count()

    def clear(self) -> None:
        """
        Removes all documents from the collection.
        Useful for full rebuilds.
        """
        logger.warning("Removing all documents from the vector store...")
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Vector store cleared")

    def get_stats(self) -> dict[str, Any]:
        """
        Returns collection statistics.

        Returns:
            Dictionary with vector store info.
        """
        return {
            "collection_name": self.collection_name,
            "total_documents": self._collection.count(),
        }
