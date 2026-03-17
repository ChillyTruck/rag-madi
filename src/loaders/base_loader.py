"""
base_loader.py — Abstract base class for all document loaders.

Defines the interface and contract that ALL loaders must fulfill.
This guarantees that each loader, regardless of the file format,
returns the same data type: a list of LoadedDocument.

Why an abstract class?
    1. Consistency: all loaders return the same structure
    2. Interchangeability: the pipeline doesn't need to know which loader it uses
    3. Documentation: the contract is explicit in the code
    4. Extensibility: adding a new format = creating a new subclass

Data structure:
    LoadedDocument is a dataclass that represents a "chunk" of a document,
    for example, a page of a PDF, a slide of a PPTX, or a cell
    of a notebook. Each LoadedDocument includes:
        - text: the textual content
        - metadata: information about origin (page, slide, cell, etc.)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LoadedDocument:
    """
    Represents a fragment of text extracted from a document, along with
    its provenance metadata.

    Attributes:
        text:      Extracted textual content.
        metadata:  Dictionary containing provenance information.
                   Always includes at least:
                       - "source": relative path to the original file
                       - "file_type": file extension
                   And depending on the file type, it may also include:
                       - "page": page number (PDF)
                       - "slide": slide number (PPTX)
                       - "cell_index": cell index (IPYNB)
                       - "cell_type": cell type (IPYNB)
                       - "section": document section (DOCX)

    Example:
        LoadedDocument(
            text="The Random Forest algorithm combines multiple trees...",
            metadata={
                "source": "MachineLearning/tema1.pdf",
                "file_type": ".pdf",
                "page": 12,
                "subject": "MachineLearning"
            }
        )
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseLoader(ABC):
    """
    Abstract base class for all document loaders.

    Each subclass implements text extraction for a specific
    format (.pdf, .pptx, .ipynb, etc.).

    Contract:
        - load() receives the path to a file and returns a list
          of LoadedDocument.
        - Each LoadedDocument represents a "logical unit" of the document:
            * PDF → one page
            * PPTX → one slide
            * IPYNB → one cell
            * DOCX → one paragraph/section
            * PY/R → the entire file or individual functions
        - Metadata ALWAYS includes "source" and "file_type".
        - If the file cannot be read, an empty list is returned
          (an unhandled exception is never raised).

    Usage:
        class MyLoader(BaseLoader):
            def load(self, file_path, data_root=None):
                ...
                return [LoadedDocument(text=..., metadata=...)]
    """

    @abstractmethod
    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Extracts text and metadata from a file.

        Args:
            file_path:  Absolute path to the file to process.
            data_root:  Absolute path to the data root folder (MADI/).
                        If provided, "source" and "subject" metadata
                        are calculated as relative paths to this folder.

        Returns:
            List of LoadedDocument with the extracted text and its metadata.
            Empty list if the file cannot be read.
        """
        ...

    def _build_base_metadata(
        self, file_path: Path, data_root: Path | None
    ) -> dict[str, Any]:
        """
        Builds the base metadata common to all loaders.

        Automatically calculates:
            - source: relative path to the file from data_root
            - file_name: name of the file
            - file_type: file extension
            - subject: subject name (first folder under MADI/)

        Args:
            file_path: Absolute path to the file.
            data_root: Absolute path to the MADI/ folder.

        Returns:
            dict containing base metadata.
        """
        metadata: dict[str, Any] = {
            "file_name": file_path.name,
            "file_type": file_path.suffix.lower(),
        }

        if data_root:
            try:
                # Relative path: "MachineLearning/tema1.pdf"
                rel_path = file_path.relative_to(data_root)
                metadata["source"] = str(rel_path)

                # Subject: first folder → "MachineLearning"
                parts = rel_path.parts
                if len(parts) > 1:
                    metadata["subject"] = parts[0]
                else:
                    metadata["subject"] = "General"
            except ValueError:
                # file_path is not inside data_root
                metadata["source"] = str(file_path)
                metadata["subject"] = "Unknown"
        else:
            metadata["source"] = str(file_path)
            metadata["subject"] = "Unknown"

        return metadata
