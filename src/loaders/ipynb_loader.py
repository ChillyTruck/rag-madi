"""
ipynb_loader.py — Text extractor for Jupyter Notebooks (.ipynb).

Uses nbformat to parse the JSON structure of a notebook and extract
the content of each cell.

Notebook Structure:
    Notebook → Cells → [markdown | code | raw]

    Each cell has:
        - cell_type: "markdown", "code", or "raw"
        - source: textual content of the cell
        - outputs: execution outputs (only in code cells)

Extraction Strategy:
    - Markdown cells: extracted as is (contain theoretical explanations)
    - Code cells: extracted with a "```python" prefix to maintain
      the context that it is code
    - Raw cells: extracted as plain text
    - Outputs: NOT extracted (they are execution results, not knowledge)

    Each cell is returned as a separate LoadedDocument with metadata
    indicating the cell type and index.

Why extract code too?
    In an educational context, the code within notebooks IS part of the
    knowledge. A Machine Learning notebook with Random Forest
    implementations is just as valuable as the theoretical notes.
"""

from pathlib import Path

from ..utils import get_logger
from .base_loader import BaseLoader, LoadedDocument

logger = get_logger(__name__)


class IpynbLoader(BaseLoader):
    """
    Loader for Jupyter Notebooks (.ipynb).

    Extracts textual content from each cell (markdown and code),
    returning one LoadedDocument per cell with relevant content.

    Usage example:
        loader = IpynbLoader()
        docs = loader.load(
            Path("MADI/MachineLearning/practica_rf.ipynb"), data_root
        )

        # docs[0].metadata → {
        #     "source": "MachineLearning/practica_rf.ipynb",
        #     "cell_index": 0,
        #     "cell_type": "markdown",
        #     "total_cells": 25
        # }
    """

    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Extracts text from a Jupyter Notebook, cell by cell.

        Args:
            file_path: Absolute path to the .ipynb notebook.
            data_root: Path to the MADI/ folder.

        Returns:
            List of LoadedDocument, one per cell with content.
        """
        try:
            import nbformat
        except ImportError:
            logger.error(
                "nbformat is not installed. Run: pip install nbformat"
            )
            return []

        documents: list[LoadedDocument] = []

        try:
            # Read the notebook (supports versions 2-4 of the format)
            with open(file_path, "r", encoding="utf-8") as f:
                notebook = nbformat.read(f, as_version=4)

            cells = notebook.get("cells", [])
            total_cells = len(cells)

            logger.info(
                "Processing notebook: %s (%d cells)", file_path.name, total_cells
            )

            for cell_idx, cell in enumerate(cells):
                cell_type = cell.get("cell_type", "unknown")
                source = cell.get("source", "").strip()

                # Skip empty cells
                if not source:
                    continue

                # Prepare text depending on cell type
                if cell_type == "code":
                    # Wrap code in a block so the RAG understands
                    # that it's code and not prose
                    text = f"```python\n{source}\n```"
                elif cell_type == "markdown":
                    text = source
                elif cell_type == "raw":
                    text = source
                else:
                    continue  # Unknown types are ignored

                # Build metadata
                metadata = self._build_base_metadata(file_path, data_root)
                metadata["cell_index"] = cell_idx
                metadata["cell_type"] = cell_type
                metadata["total_cells"] = total_cells

                documents.append(LoadedDocument(text=text, metadata=metadata))

            logger.info(
                "Processed notebook: %s → %d cells with content",
                file_path.name,
                len(documents),
            )

        except Exception as e:
            logger.error(
                "Error processing notebook %s: %s", file_path.name, e
            )

        return documents
