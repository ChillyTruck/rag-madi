"""
code_loader.py — Text extractor for code files (.py, .R).

Simple but effective strategy: read the entire file as plain text,
but with basic structure detection (functions, classes, comments).

Why not a full AST parser?
    For an academic RAG, the most valuable part of the code is:
    1. The comments and docstrings (they explain what the code does)
    2. Function/class definitions (they give structure)
    3. The code itself (algorithm implementations)

    A full AST parser would be overkill for this first phase. Plain text
    with structure markers is enough for the RAG to understand
    the context.

Supported formats:
    - .py  → Python (detects functions with `def`, classes with `class`)
    - .R   → R (detects functions with `<- function`, comments with `#`)

The entire file is returned as ONE LoadedDocument. Secondary
chunking (in processing/chunker.py) will take care of fragmenting it.
"""

from pathlib import Path

from ..utils import get_logger
from .base_loader import BaseLoader, LoadedDocument

logger = get_logger(__name__)


class CodeLoader(BaseLoader):
    """
    Loader for source code files (.py, .R).

    Reads the entire file and returns it as a LoadedDocument
    with metadata about the language and the detected functions/classes.

    Usage example:
        loader = CodeLoader()
        docs = loader.load(Path("MADI/MachineLearning/Example.py"), data_root)

        # docs[0].metadata → {
        #     "source": "MachineLearning/Class3/Class_SVM/Example.py",
        #     "language": "python",
        #     "functions": ["train_svm", "predict", "plot_decision_boundary"],
        #     "classes": ["SVMClassifier"]
        # }
    """

    # Extension to language name map
    LANGUAGE_MAP = {
        ".py": "python",
        ".R": "r",
        ".r": "r",
    }

    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Reads a source code file and extracts its content with metadata.

        Args:
            file_path: Absolute path to the code file.
            data_root: Path to the MADI/ folder.

        Returns:
            List with a single LoadedDocument containing the complete code.
        """
        documents: list[LoadedDocument] = []

        try:
            # Try to read with UTF-8, fallback to latin-1
            try:
                text = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = file_path.read_text(encoding="latin-1")
                logger.debug(
                    "File %s read with latin-1 encoding", file_path.name
                )

            if not text.strip():
                logger.debug("Empty code file: %s", file_path.name)
                return []

            # Detect the language
            language = self.LANGUAGE_MAP.get(
                file_path.suffix.lower(), "unknown"
            )

            # Wrap in code block for context
            wrapped_text = f"```{language}\n{text.strip()}\n```"

            # Extract function and class names (shallow analysis)
            functions = self._extract_function_names(text, language)
            classes = self._extract_class_names(text, language)

            # Build metadata
            metadata = self._build_base_metadata(file_path, data_root)
            metadata["language"] = language
            metadata["line_count"] = len(text.splitlines())
            if functions:
                metadata["functions"] = functions
            if classes:
                metadata["classes"] = classes

            documents.append(
                LoadedDocument(text=wrapped_text, metadata=metadata)
            )

            logger.info(
                "Processed code: %s (%s, %d lines, %d functions)",
                file_path.name,
                language,
                metadata["line_count"],
                len(functions),
            )

        except Exception as e:
            logger.error(
                "Error processing code %s: %s", file_path.name, e
            )

        return documents

    @staticmethod
    def _extract_function_names(text: str, language: str) -> list[str]:
        """
        Extracts function names from the source code.

        Uses simple pattern-based text detection (no AST).
        Sufficient for metadata; not intended to be exhaustive.
        """
        functions: list[str] = []

        for line in text.splitlines():
            stripped = line.strip()

            if language == "python":
                # Detect: def function_name(
                if stripped.startswith("def ") and "(" in stripped:
                    name = stripped[4 : stripped.index("(")].strip()
                    if name and not name.startswith("_"):
                        functions.append(name)

            elif language == "r":
                # Detect: name <- function( or name = function(
                if "<- function" in stripped or "= function" in stripped:
                    parts = stripped.split("<-")
                    if len(parts) < 2:
                        parts = stripped.split("=")
                    if parts:
                        name = parts[0].strip()
                        if name:
                            functions.append(name)

        return functions

    @staticmethod
    def _extract_class_names(text: str, language: str) -> list[str]:
        """
        Extracts class names from the source code (Python only).
        """
        classes: list[str] = []

        if language != "python":
            return classes

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("class "):
                # Detect: class ClassName( or class ClassName:
                name_part = stripped[6:]
                for sep in ("(", ":"):
                    if sep in name_part:
                        name_part = name_part[: name_part.index(sep)]
                        break
                name = name_part.strip()
                if name:
                    classes.append(name)

        return classes
