"""
retriever.py — Semantic searcher for relevant chunks.

It is the "brain" of retrieval: it receives a natural language question,
converts it into an embedding, searches ChromaDB for the most similar chunks,
and returns the filtered and sorted results.

Search flow:
    1. User asks a question: "What is Random Forest?"
    2. Retriever generates the question embedding (via Embedder)
    3. ChromaDB searches for the N closest chunks (via VectorStore)
    4. They are filtered by score_threshold (discarding irrelevant results)
    5. Chunks are returned with their text, metadata and score

This module connects Embedder and VectorStore, acting as the
retrieval layer that the generation module will consume.
"""

from dataclasses import dataclass, field
from typing import Any

from ..utils import get_logger, get_config
from .embedder import Embedder
from .vector_store import VectorStore

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    """
    Result of a retrieval search.

    Attributes:
        chunk_id: Chunk identifier.
        text: Textual content of the chunk.
        metadata: Provenance metadata.
        score: Similarity score (0-1, higher = more relevant).
               Calculated as 1 - cosine distance.
    """

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


class Retriever:
    """
    Semantic searcher that finds the most relevant chunks
    for a user's question.

    Combines Embedder (to convert the query into a vector) and VectorStore
    (to find the closest vectors).

    Example:
        retriever = Retriever()
        results = retriever.search("What is Random Forest?")

        for result in results:
            print(f"[{result.score:.2f}] {result.metadata['source']}")
            print(result.text[:200])
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ):
        """
        Initializes the Retriever.

        If components are not provided, they are created with default config.

        Args:
            embedder: Embedder instance.
            vector_store: VectorStore instance.
            top_k: Number of results to return.
            score_threshold: Minimum relevance threshold (0.0 to 1.0).
        """
        try:
            config = get_config()
        except FileNotFoundError:
            config = {}

        self.embedder = embedder or Embedder()
        self.vector_store = vector_store or VectorStore()
        self.top_k = top_k or config.get("top_k", 5)
        self.score_threshold = score_threshold or config.get(
            "score_threshold", 0.3
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filter_subject: str | None = None,
    ) -> list[RetrievalResult]:
        """
        Searches for the most relevant chunks for a question.

        Args:
            query: User's question in natural language.
            top_k: Number of results (overrides default).
            filter_subject: Filter by subject (e.g. "MachineLearning").

        Returns:
            List of RetrievalResult ordered by relevance (highest first).
        """
        k = top_k or self.top_k

        logger.info("Searching: '%s' (top_k=%d)", query, k)

        # 1. Convert question to embedding
        query_embedding = self.embedder.embed_text(query)

        # 2. Search in ChromaDB
        where = None
        if filter_subject:
            where = {"subject": filter_subject}
            logger.info("Filtering by subject: %s", filter_subject)

        raw_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k,
            where=where,
        )

        # 3. Convert to RetrievalResult with scores
        results: list[RetrievalResult] = []

        for i, chunk_id in enumerate(raw_results["ids"]):
            # ChromaDB returns cosine distance (0 = identical, 2 = opposite)
            # Convert to similarity score (1 = identical, 0 = irrelevant)
            distance = raw_results["distances"][i]
            score = 1.0 - distance

            # Filter by relevance threshold
            if score < self.score_threshold:
                logger.debug(
                    "Chunk %s discarded (score=%.3f < threshold=%.3f)",
                    chunk_id,
                    score,
                    self.score_threshold,
                )
                continue

            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    text=raw_results["documents"][i],
                    metadata=raw_results["metadatas"][i],
                    score=score,
                )
            )

        # Sort by descending score (most relevant first)
        results.sort(key=lambda r: r.score, reverse=True)

        logger.info(
            "Results: %d relevant chunks found "
            "(discarded %d due to threshold)",
            len(results),
            len(raw_results["ids"]) - len(results),
        )

        return results
