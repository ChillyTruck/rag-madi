"""
cleaner.py — Extraction text normalization and cleaning.

After the loaders extract text from documents, that text
usually comes "dirty": multiple consecutive line breaks, duplicated
spaces, control characters, etc. This module normalizes it.

Why clean BEFORE chunking?
    1. Reduce noise in embeddings (garbage characters distort
       the vector representation)
    2. More compact and meaningful chunks
    3. Better experience when inspecting the extracted chunks

Cleaning rules:
    1. Remove control characters (except \\n and \\t)
    2. Normalize Unicode (NFC) for accent consistency
    3. Collapse multiple consecutive whitespaces
    4. Collapse more than 2 consecutive line breaks into 2
    5. Remove spaces at the beginning/end of each line
    6. Remove lines that are just ellipses or hyphens
"""

import re
import unicodedata

from ..utils import get_logger

logger = get_logger(__name__)


def clean_text(text: str) -> str:
    """
    Normalizes and cleans text extracted from a document.

    Applies all cleaning rules in order. Designed to be
    idempotent: applying it twice produces the same result.

    Args:
        text: Raw text extracted by a loader.

    Returns:
        Cleaned and normalized text.

    Example:
        >>> clean_text("  Hola   mundo  \\n\\n\\n\\n  foo  ")
        'Hola mundo\\n\\nfoo'
    """
    if not text:
        return ""

    # 1. Normalize Unicode (NFC)
    # Ensures that "á" is a single character and not "a" + combining accent.
    # Important for documents with accents in Spanish.
    text = unicodedata.normalize("NFC", text)

    # 2. Remove control characters (except line breaks and tabs)
    # Some PDFs insert characters like \x00, \x0c (form feed), etc.
    text = re.sub(r"[^\S\n\t]", " ", text)  # Normalize Unicode whitespace
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # 3. Replace tabs with spaces
    text = text.replace("\t", " ")

    # 4. Collapse multiple spaces into a single one (within each line)
    text = re.sub(r" {2,}", " ", text)

    # 5. Remove spaces at the beginning and end of each line
    lines = [line.strip() for line in text.splitlines()]

    # 6. Remove lines that are just noise
    # (ellipses, hyphens, repeated asterisks)
    cleaned_lines: list[str] = []
    for line in lines:
        # Skip lines that are only visual separators
        if re.match(r"^[\.\-\*_=~]{3,}$", line):
            continue
        cleaned_lines.append(line)

    # 7. Collapse more than 2 consecutive line breaks into 2
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_code_text(text: str) -> str:
    """
    Specialized cleaning for code blocks.

    More conservative than clean_text: maintains indentation and code
    structure, but removes excessive empty lines.

    Args:
        text: Extracted code block.

    Returns:
        Clean code with preserved indentation.
    """
    if not text:
        return ""

    # Normalize Unicode
    text = unicodedata.normalize("NFC", text)

    # Remove control characters (preserve \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Collapse more than 2 consecutive empty lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
