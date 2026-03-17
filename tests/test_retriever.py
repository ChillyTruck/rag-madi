"""
Tests for the retriever (semantic search).

Note: These tests require dependencies to be installed.
Tests that require the embeddings model or ChromaDB are
marked with @pytest.mark.slow to allow skipping them in fast CI.
"""

import pytest

from src.retrieval.retriever import RetrievalResult


class TestRetrievalResult:
    """Tests for the RetrievalResult structure."""

    def test_creation(self):
        """Verifies that RetrievalResult is created correctly."""
        result = RetrievalResult(
            chunk_id="ml_tema1_p12_c3",
            text="Random Forest is an ensemble...",
            metadata={"source": "tema1.pdf", "subject": "MachineLearning"},
            score=0.85,
        )
        assert result.chunk_id == "ml_tema1_p12_c3"
        assert result.score == 0.85
        assert result.metadata["subject"] == "MachineLearning"

    def test_default_score(self):
        """Default score is 0.0."""
        result = RetrievalResult(chunk_id="test", text="test")
        assert result.score == 0.0

    def test_sorting_by_score(self):
        """Results can be sorted by score."""
        results = [
            RetrievalResult(chunk_id="a", text="a", score=0.5),
            RetrievalResult(chunk_id="b", text="b", score=0.9),
            RetrievalResult(chunk_id="c", text="c", score=0.7),
        ]
        sorted_results = sorted(results, key=lambda r: r.score, reverse=True)
        assert sorted_results[0].chunk_id == "b"
        assert sorted_results[1].chunk_id == "c"
        assert sorted_results[2].chunk_id == "a"
