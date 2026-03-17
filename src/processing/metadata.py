"""
metadata.py — Metadata generation and enrichment per chunk.

After chunking, each chunk has basic metadata inherited from the
loader (source, subject, page/slide/cell). This module adds additional
metadata that is useful for retrieval and traceability.

Metadata generated here:
    - chunk_id: Unique chunk identifier (for traceability)
    - char_count: Chunk length in characters
    - word_count: Number of words in the chunk
    - has_code: If the chunk contains code blocks

Why generate a chunk_id?
    Because when the LLM responds "according to the Random Forest topic...",
    we need to be able to trace EXACTLY where that information came from.
    The chunk_id provides a unique and readable identifier:
        "MachineLearning_topic1_p12_c3"
    (subject_file_page12_chunk3)
"""

import re
from pathlib import Path

from ..loaders.base_loader import LoadedDocument
from ..utils import get_logger

logger = get_logger(__name__)


def generate_chunk_id(metadata: dict) -> str:
    """
    Generates a unique and readable identifier for a chunk.

    Format: {subject}_{filename}_{location}_{chunk_index}

    Examples:
        - "MachineLearning_topic1_p12_c3"        (PDF, page 12, chunk 3)
        - "DeepLearning_cnn_lab_s5_c1"           (PPTX, slide 5, chunk 1)
        - "MachineLearning_practice_rf_cell8_c0" (IPYNB, cell 8, chunk 0)

    Args:
        metadata: Dictionary of chunk metadata.

    Returns:
        String unique identifier.
    """
    # ID components
    subject = metadata.get("subject", "unknown")
    file_name = Path(metadata.get("file_name", "unknown")).stem
    chunk_idx = metadata.get("chunk_index", 0)

    # Clean names: lowercase, alphanumerics and underscores only
    subject_clean = _sanitize(subject)
    file_clean = _sanitize(file_name)

    # Localization part based on file type
    location = ""
    if "page" in metadata:
        location = f"_p{metadata['page']}"
    elif "slide" in metadata:
        location = f"_s{metadata['slide']}"
    elif "cell_index" in metadata:
        location = f"_cell{metadata['cell_index']}"
    elif "section_index" in metadata:
        location = f"_sec{metadata['section_index']}"

    import uuid
    unique_suffix = uuid.uuid4().hex[:6]
    return f"{subject_clean}_{file_clean}{location}_c{chunk_idx}_{unique_suffix}"


def enrich_chunk_metadata(chunks: list[LoadedDocument]) -> list[LoadedDocument]:
    """
    Adds additional metadata to each chunk.

    Added metadata:
        - chunk_id: Unique readable identifier
        - char_count: Length in characters
        - word_count: Number of words
        - has_code: If it contains code (``` blocks)

    Args:
        chunks: List of already chunked LoadedDocument.

    Returns:
        The same list with enriched metadata (modifies in-place
        but also returns the reference for convenience).
    """
    for chunk in chunks:
        # Generate unique ID
        chunk.metadata["chunk_id"] = generate_chunk_id(chunk.metadata)

        # Basic text statistics
        chunk.metadata["char_count"] = len(chunk.text)
        chunk.metadata["word_count"] = len(chunk.text.split())

        # Detect if it contains code
        chunk.metadata["has_code"] = "```" in chunk.text

    logger.info("Enriched metadata for %d chunks", len(chunks))

    return chunks


def _sanitize(text: str) -> str:
    """
    Cleans a text for use as part of an ID.
    Converts to lowercase, replaces spaces and special characters
    with underscores, and truncates to 30 characters.
    """
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9_]", "_", text)
    text = re.sub(r"_+", "_", text)  # Collapse multiple underscores
    text = text.strip("_")
    return text[:30]  # Truncate for manageable IDs
