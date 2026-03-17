"""
chunker.py — Splitting text into chunks for indexing.

Divides long texts (a PDF page, a DOCX section, etc.)
into smaller fragments that can be individually indexed
by the vector store.

Why split (chunking)?
    Embedding models have a maximum input length
    (512-8192 tokens). Furthermore, smaller, focused chunks produce
    better retrieval: an 800-character chunk about "Random Forest"
    is more relevant than an entire page where Random Forest is only
    one paragraph.

Strategy: Recursive Character Text Splitting
    It is the most used strategy in RAG (LangChain implements it as
    RecursiveCharacterTextSplitter). The idea:

    1. Try to split by natural text separators, starting
       with the most significant ones:
       - "\\n\\n" (paragraphs)
       - "\\n" (line breaks)
       - ". " (sentences)
       - " " (words)
    2. If a resulting chunk is larger than chunk_size, try to split it
       by the next separator.
    3. Maintain an overlap between consecutive chunks so as not to lose
       context at the boundaries.

Configurable parameters (from settings.yaml):
    - chunk_size: Maximum size of each chunk (in characters). Default: 800
    - chunk_overlap: Overlap between chunks. Default: 120
    - min_chunk_size: Minimum size to not discard a chunk. Default: 50
"""

from ..loaders.base_loader import LoadedDocument
from ..utils import get_logger, get_config

logger = get_logger(__name__)

# Ordered separators from most significant to least significant
SEPARATORS = ["\n\n", "\n", ". ", " "]


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    min_chunk_size: int = 50,
) -> list[str]:
    """
    Splits text into chunks using recursive character splitting.

    Args:
        text:           Text to split.
        chunk_size:     Maximum size of each chunk (characters).
        chunk_overlap:  Overlap between consecutive chunks.
        min_chunk_size: Minimum size; smaller chunks are discarded.

    Returns:
        List of strings, each one a chunk of the original text.

    Example:
        >>> chunks = chunk_text("long text...", chunk_size=800, chunk_overlap=120)
        >>> len(chunks)
        5
        >>> all(len(c) <= 800 for c in chunks)
        True
    """
    if not text or not text.strip():
        return []

    # If the text already fits in a chunk, return it directly
    if len(text) <= chunk_size:
        if len(text) >= min_chunk_size:
            return [text]
        return []

    return _recursive_split(text, SEPARATORS, chunk_size, chunk_overlap, min_chunk_size)


def _recursive_split(
    text: str,
    separators: list[str],
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
) -> list[str]:
    """
    Recursive implementation of splitting.

    Tries to split by the first available separator. If any resulting
    fragment is still too long, resorts to the next separator.
    """
    if not separators:
        # Last resort: split by characters
        return _split_by_characters(text, chunk_size, chunk_overlap, min_chunk_size)

    separator = separators[0]
    remaining_separators = separators[1:]

    # Split by the current separator
    parts = text.split(separator)

    chunks: list[str] = []
    current_chunk = ""

    for part in parts:
        # Would this fragment fit into the current chunk?
        candidate = (
            current_chunk + separator + part if current_chunk else part
        )

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            # Save the current chunk if it's large enough
            if current_chunk and len(current_chunk) >= min_chunk_size:
                chunks.append(current_chunk)

            # If 'part' alone is too long, split recursively
            if len(part) > chunk_size:
                sub_chunks = _recursive_split(
                    part, remaining_separators, chunk_size, chunk_overlap, min_chunk_size
                )
                if sub_chunks:
                    chunks.extend(sub_chunks)
                current_chunk = ""
            else:
                current_chunk = part

    # Do not forget the last chunk
    if current_chunk and len(current_chunk) >= min_chunk_size:
        chunks.append(current_chunk)

    # Apply overlap: add the end of the previous chunk to the start of the next
    if chunk_overlap > 0 and len(chunks) > 1:
        chunks = _apply_overlap(chunks, chunk_overlap)

    return chunks


def _split_by_characters(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
) -> list[str]:
    """
    Last resort: split by character count.
    Used when no natural separator works.
    """
    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if len(chunk) >= min_chunk_size:
            chunks.append(chunk)

        start = end - chunk_overlap if chunk_overlap > 0 else end

    return chunks


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    """
    Applies overlap between consecutive chunks.

    Adds the last 'overlap' characters from the previous chunk to the start
    of the next chunk. This helps maintain context at the boundaries.
    """
    if len(chunks) <= 1:
        return chunks

    overlapped: list[str] = [chunks[0]]  # First chunk without changes

    for i in range(1, len(chunks)):
        prev_chunk = chunks[i - 1]
        # Take the end of the previous chunk as context
        overlap_text = prev_chunk[-overlap:] if len(prev_chunk) > overlap else prev_chunk
        overlapped.append(overlap_text + chunks[i])

    return overlapped


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_chunk_size: int | None = None,
) -> list[LoadedDocument]:
    """
    Splits a list of LoadedDocument into chunks, preserving
    the metadata of each original document.

    Each chunk inherits the metadata from the original document and adds
    a "chunk_index" to identify its position.

    Args:
        documents:      List of LoadedDocument to split.
        chunk_size:     Maximum size per chunk. If None, read from config.
        chunk_overlap:  Overlap. If None, read from config.
        min_chunk_size: Minimum size. If None, read from config.

    Returns:
        List of LoadedDocument with the resulting chunks.

    Example:
        >>> docs = [LoadedDocument(text="long text...", metadata={...})]
        >>> chunks = chunk_documents(docs)
        >>> chunks[0].metadata["chunk_index"]
        0
    """
    # Read configuration values if not provided
    if chunk_size is None or chunk_overlap is None or min_chunk_size is None:
        try:
            config = get_config()
            chunk_size = chunk_size or config.get("chunk_size", 800)
            chunk_overlap = chunk_overlap or config.get("chunk_overlap", 120)
            min_chunk_size = min_chunk_size or config.get("min_chunk_size", 50)
        except FileNotFoundError:
            chunk_size = chunk_size or 800
            chunk_overlap = chunk_overlap or 120
            min_chunk_size = min_chunk_size or 50

    chunked_docs: list[LoadedDocument] = []

    for doc in documents:
        text_chunks = chunk_text(
            doc.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=min_chunk_size,
        )

        for chunk_idx, chunk_text_content in enumerate(text_chunks):
            # Copy metadata from the original document and add chunk info
            chunk_metadata = doc.metadata.copy()
            chunk_metadata["chunk_index"] = chunk_idx
            chunk_metadata["total_chunks"] = len(text_chunks)

            chunked_docs.append(
                LoadedDocument(text=chunk_text_content, metadata=chunk_metadata)
            )

    logger.info(
        "Chunking completed: %d documents → %d chunks",
        len(documents),
        len(chunked_docs),
    )

    return chunked_docs
