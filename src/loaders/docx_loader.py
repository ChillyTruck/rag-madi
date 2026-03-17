"""
docx_loader.py — Text extractor for Word (.docx) files.

Uses python-docx to extract text paragraph by paragraph, maintaining
the logical structure of the document.

DOCX Structure:
    Document → Paragraphs → Runs (formatted fragments)

    A paragraph can have an associated style (Heading 1, Heading 2, Normal, etc.).
    We use header styles to divide the document into logical sections.

Extraction Strategy:
    Instead of returning a LoadedDocument for each paragraph (which would be too many),
    we group the paragraphs by section (defined by headings).
    Each section becomes a LoadedDocument with the "section" metadata.

    If the document has no headings, it is returned as a single LoadedDocument.

Limitations:
    - DOES NOT extract images
    - DOES NOT extract tables (could be added)
    - Headers and footers are not included
"""

from pathlib import Path

from ..utils import get_logger
from .base_loader import BaseLoader, LoadedDocument

logger = get_logger(__name__)


class DocxLoader(BaseLoader):
    """
    Loader for Word (.docx) files.

    Groups paragraphs by section (based on Heading styles)
    and returns one LoadedDocument per section.
    """

    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Extracts text from a DOCX file, grouped by sections.

        Args:
            file_path: Absolute path to the DOCX file.
            data_root: Path to the MADI/ folder.

        Returns:
            List of LoadedDocument, one per document section.
        """
        try:
            from docx import Document
        except ImportError:
            logger.error(
                "python-docx is not installed. Run: pip install python-docx"
            )
            return []

        documents: list[LoadedDocument] = []

        try:
            doc = Document(str(file_path))

            logger.info(
                "Processing DOCX: %s (%d paragraphs)",
                file_path.name,
                len(doc.paragraphs),
            )

            # Group paragraphs by section (heading)
            sections: list[tuple[str, list[str]]] = []
            current_heading = "No section"
            current_paragraphs: list[str] = []

            for para in doc.paragraphs:
                text = para.text.strip()
                if not text:
                    continue

                # Detect if it is a heading (section title)
                style_name = para.style.name if para.style else ""
                is_heading = style_name.startswith("Heading")

                if is_heading:
                    # Save previous section if it has content
                    if current_paragraphs:
                        sections.append((current_heading, current_paragraphs))
                    current_heading = text
                    current_paragraphs = []
                else:
                    current_paragraphs.append(text)

            # Do not forget the last section
            if current_paragraphs:
                sections.append((current_heading, current_paragraphs))

            # If there were no headings, everything goes into a single section
            if not sections:
                all_text = "\n".join(
                    p.text.strip() for p in doc.paragraphs if p.text.strip()
                )
                if all_text:
                    metadata = self._build_base_metadata(file_path, data_root)
                    metadata["section"] = "Full document"
                    metadata["section_index"] = 1
                    metadata["total_sections"] = 1
                    documents.append(
                        LoadedDocument(text=all_text, metadata=metadata)
                    )
            else:
                # Create a LoadedDocument per section
                for idx, (heading, paragraphs) in enumerate(sections):
                    section_text = f"{heading}\n\n" + "\n".join(paragraphs)

                    metadata = self._build_base_metadata(file_path, data_root)
                    metadata["section"] = heading
                    metadata["section_index"] = idx + 1
                    metadata["total_sections"] = len(sections)

                    documents.append(
                        LoadedDocument(text=section_text.strip(), metadata=metadata)
                    )

            logger.info(
                "Processed DOCX: %s → %d sections",
                file_path.name,
                len(documents),
            )

        except Exception as e:
            logger.error("Error processing DOCX %s: %s", file_path.name, e)

        return documents
