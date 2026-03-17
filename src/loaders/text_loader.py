"""
text_loader.py — Text extractor for plain text files (.txt, .tex).

The simplest loader: reads the entire file as plain text.

Supported formats:
    - .txt → Plain text (class notes, memos, etc.)
    - .tex → LaTeX (markup is kept as is; the chunker can
              clean it up later if necessary)

Each file is returned as a single LoadedDocument. Secondary
chunking will take care of fragmenting it if necessary.
"""

from pathlib import Path

from ..utils import get_logger
from .base_loader import BaseLoader, LoadedDocument

logger = get_logger(__name__)


class TextLoader(BaseLoader):
    """
    Loader for plain text files (.txt, .tex).

    Reads the entire file and returns it as a LoadedDocument.

    Usage example:
        loader = TextLoader()
        docs = loader.load(Path("MADI/CloudComputing/Clase1.txt"), data_root)

        # docs[0].text → "Content of the class notes..."
        # docs[0].metadata → {
        #     "source": "CloudComputing/Clase1.txt",
        #     "file_type": ".txt",
        #     "line_count": 150
        # }
    """

    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Reads a plain text file.

        Tries UTF-8 first, with a fallback to latin-1 for files
        with special characters (accents, tildes, etc.) that might fail.

        Args:
            file_path: Absolute path to the text file.
            data_root: Path to the MADI/ folder.

        Returns:
            List with a single LoadedDocument, or empty if the file
            is empty or cannot be read.
        """
        documents: list[LoadedDocument] = []

        try:
            # Read with encoding fallback
            try:
                text = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = file_path.read_text(encoding="latin-1")
                logger.debug(
                    "File %s read with latin-1 encoding", file_path.name
                )

            if not text.strip():
                logger.debug("Empty text file: %s", file_path.name)
                return []

            # Build metadata
            metadata = self._build_base_metadata(file_path, data_root)
            metadata["line_count"] = len(text.splitlines())

            documents.append(
                LoadedDocument(text=text.strip(), metadata=metadata)
            )

            logger.info(
                "Processed text: %s (%d lines)",
                file_path.name,
                metadata["line_count"],
            )

        except Exception as e:
            logger.error(
                "Error processing text %s: %s", file_path.name, e
            )

        return documents
