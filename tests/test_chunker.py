"""
Tests for the chunker (text fragmentation).
"""

import pytest

from src.processing.chunker import chunk_text, chunk_documents
from src.loaders.base_loader import LoadedDocument


class TestChunkText:
    """Tests for the chunk_text function."""

    def test_short_text_no_split(self):
        """Short texts are not fragmented."""
        result = chunk_text("Hello world", chunk_size=800)
        assert len(result) == 0  # Smaller than default min_chunk_size (50)

    def test_short_text_above_minimum(self):
        """Short texts but above the minimum are returned as is."""
        text = "a" * 100
        result = chunk_text(text, chunk_size=800, min_chunk_size=50)
        assert len(result) == 1
        assert result[0] == text

    def test_long_text_splits(self):
        """Long texts are fragmented correctly."""
        # Create 2000 character text with paragraphs
        text = "\n\n".join([f"Paragraph {i}. " * 20 for i in range(10)])
        result = chunk_text(text, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
        assert len(result) > 1
        assert all(len(chunk) <= 300 + 50 for chunk in result)  # Margin for overlap

    def test_empty_text(self):
        """Empty text returns an empty list."""
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_respects_min_chunk_size(self):
        """Chunks smaller than min_chunk_size are discarded."""
        result = chunk_text("Hi", chunk_size=800, min_chunk_size=50)
        assert len(result) == 0


class TestChunkDocuments:
    """Tests for the chunk_documents function."""

    def test_preserves_metadata(self):
        """Verifies that original document metadata is preserved."""
        docs = [
            LoadedDocument(
                text="a" * 200,
                metadata={"source": "test.pdf", "page": 1},
            )
        ]
        chunks = chunk_documents(
            docs, chunk_size=100, chunk_overlap=0, min_chunk_size=10
        )
        assert len(chunks) > 0
        assert chunks[0].metadata["source"] == "test.pdf"
        assert chunks[0].metadata["page"] == 1
        assert "chunk_index" in chunks[0].metadata
