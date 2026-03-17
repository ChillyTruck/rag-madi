"""
pptx_loader.py — Text extractor for PowerPoint (.pptx) files.

Uses python-pptx to iterate over each slide and extract the text
from all shapes that contain a text_frame.

PPTX Structure:
    Presentation → Slides → Shapes → Text Frames → Paragraphs → Runs

    A "shape" can be a text box, title, table, etc.
    We only extract shapes that have a text_frame (i.e., contain
    visible text on the slide).

Each slide is returned as a separate LoadedDocument, with
the "slide" metadata indicating the slide number (1-indexed).

Limitations:
    - DOES NOT extract text from embedded images
    - DOES NOT extract speaker notes (could be added)
    - Tables within slides are extracted as plain text without structure
"""

from pathlib import Path

from ..utils import get_logger
from .base_loader import BaseLoader, LoadedDocument

logger = get_logger(__name__)


class PptxLoader(BaseLoader):
    """
    Loader for PowerPoint (.pptx) files.

    Extracts text from each slide by iterating over all shapes
    that contain text.

    Usage example:
        loader = PptxLoader()
        docs = loader.load(Path("MADI/DataScience/Introduction_DS.pptx"), data_root)

        # docs[0].metadata → {
        #     "source": "DataScience/Clase1/IntroYpdf/Introduction_DS.pptx",
        #     "slide": 1,
        #     "total_slides": 30,
        #     "slide_title": "Introducción a Data Science"
        # }
    """

    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Extracts text from a PPTX file, slide by slide.

        Args:
            file_path: Absolute path to the PPTX file.
            data_root: Path to the MADI/ folder to calculate relative paths.

        Returns:
            List of LoadedDocument, one for each slide with text.
        """
        try:
            from pptx import Presentation
        except ImportError:
            logger.error(
                "python-pptx is not installed. Run: pip install python-pptx"
            )
            return []

        documents: list[LoadedDocument] = []

        try:
            prs = Presentation(str(file_path))
            total_slides = len(prs.slides)

            logger.info(
                "Processing PPTX: %s (%d slides)",
                file_path.name,
                total_slides,
            )

            for slide_idx, slide in enumerate(prs.slides):
                slide_texts: list[str] = []
                slide_title: str | None = None

                for shape in slide.shapes:
                    # Attempt to capture the slide title
                    if shape.has_text_frame:
                        # The first shape with text is usually the title
                        shape_text = shape.text_frame.text.strip()
                        if shape_text:
                            if slide_title is None and hasattr(shape, "name"):
                                # Titles are often in shapes named "Title"
                                if "title" in shape.name.lower():
                                    slide_title = shape_text

                            slide_texts.append(shape_text)

                    # Extract text from tables within the slide
                    if shape.has_table:
                        for row in shape.table.rows:
                            row_text = " | ".join(
                                cell.text.strip()
                                for cell in row.cells
                                if cell.text.strip()
                            )
                            if row_text:
                                slide_texts.append(row_text)

                # Join all text from the slide
                full_text = "\n".join(slide_texts)

                if not full_text.strip():
                    continue

                # Build metadata
                metadata = self._build_base_metadata(file_path, data_root)
                metadata["slide"] = slide_idx + 1  # 1-indexed
                metadata["total_slides"] = total_slides
                if slide_title:
                    metadata["slide_title"] = slide_title

                documents.append(
                    LoadedDocument(text=full_text.strip(), metadata=metadata)
                )

            logger.info(
                "Processed PPTX: %s → %d slides with text",
                file_path.name,
                len(documents),
            )

        except Exception as e:
            logger.error("Error processing PPTX %s: %s", file_path.name, e)

        return documents
