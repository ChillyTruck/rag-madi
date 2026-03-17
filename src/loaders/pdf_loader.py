"""
pdf_loader.py — Text extractor for PDF files.

Uses PyMuPDF (imported as 'fitz') to extract text page by page.

Why PyMuPDF and not pdfplumber or PyPDF2?
    - PyMuPDF is 5-10x faster than alternatives
    - Better text extraction on PDFs with complex layouts
    - Native handling of document metadata
    - Support for PDFs with multiple columns

Each page is returned as a separate LoadedDocument, with the "page"
metadata indicating the page number (1-indexed for humans).

Limitations:
    - DOES NOT perform OCR. If a PDF is scanned (image), little to no text
      will be extracted. OCR with pytesseract could be added in the future.
    - Complex tables may lose their structure when extracted as plain text.
"""

from pathlib import Path

from ..utils import get_logger
from .base_loader import BaseLoader, LoadedDocument

logger = get_logger(__name__)


class PdfLoader(BaseLoader):
    """
    Loader for PDF files.

    Extracts text from each page of the PDF and returns one LoadedDocument
    per page with provenance metadata.

    Usage example:
        loader = PdfLoader()
        docs = loader.load(Path("MADI/MachineLearning/tema1.pdf"), data_root)

        # docs[0].text → text from page 1
        # docs[0].metadata → {
        #     "source": "MachineLearning/tema1.pdf",
        #     "file_type": ".pdf",
        #     "subject": "MachineLearning",
        #     "page": 1,
        #     "total_pages": 45
        # }
    """

    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Extracts text from a PDF file, page by page.

        Args:
            file_path: Absolute path to the PDF file.
            data_root: Path to the MADI/ folder to calculate relative paths.

        Returns:
            List of LoadedDocument, one for each page with text.
            Empty or whitespace-only pages are discarded.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error(
                "PyMuPDF is not installed. Run: pip install PyMuPDF"
            )
            return []

        documents: list[LoadedDocument] = []

        try:
            doc = fitz.open(str(file_path))
            total_pages = len(doc)

            logger.info(
                "Processing PDF: %s (%d pages)", file_path.name, total_pages
            )

            for page_num in range(total_pages):
                page = doc[page_num]

                # Extract text from the page
                text = page.get_text("text")

                # Skip empty pages
                if not text or not text.strip():
                    logger.debug(
                        "Empty page %d in %s, skipping",
                        page_num + 1,
                        file_path.name,
                    )
                    continue

                # Build metadata
                metadata = self._build_base_metadata(file_path, data_root)
                metadata["page"] = page_num + 1  # 1-indexed for humans
                metadata["total_pages"] = total_pages

                documents.append(LoadedDocument(text=text.strip(), metadata=metadata))

            doc.close()

            logger.info(
                "Processed PDF: %s → %d pages with text",
                file_path.name,
                len(documents),
            )

        except Exception as e:
            logger.error("Error processing PDF %s: %s", file_path.name, e)

        return documents
