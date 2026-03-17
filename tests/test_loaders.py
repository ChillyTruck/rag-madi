"""
Tests for document loaders.

These tests verify that each loader can:
1. Initialize correctly
2. Handle non-existent files (return empty list)
3. Produce LoadedDocument with expected basic metadata
"""

import pytest
from pathlib import Path

from src.loaders import (
    PdfLoader,
    PptxLoader,
    DocxLoader,
    IpynbLoader,
    CodeLoader,
    TextLoader,
    HtmlLoader,
    get_loader,
    LOADER_MAP,
)
from src.loaders.base_loader import LoadedDocument


class TestLoaderMap:
    """Tests for the extension-to-loader map."""

    def test_supported_extensions(self):
        """Verifies that all expected extensions are mapped."""
        expected = [".pdf", ".pptx", ".docx", ".ipynb", ".py", ".R", ".txt", ".tex", ".html"]
        for ext in expected:
            assert ext in LOADER_MAP, f"Extension {ext} is not in LOADER_MAP"

    def test_get_loader_returns_correct_class(self):
        """Verifies that get_loader returns the correct class."""
        assert get_loader(".pdf") is PdfLoader
        assert get_loader(".ipynb") is IpynbLoader
        assert get_loader(".py") is CodeLoader

    def test_get_loader_unknown_extension(self):
        """Unknown extensions return None."""
        assert get_loader(".xyz") is None
        assert get_loader(".mp4") is None


class TestLoadedDocument:
    """Tests for the LoadedDocument structure."""

    def test_creation(self):
        """Verifies that LoadedDocument is created correctly."""
        doc = LoadedDocument(
            text="Hello world",
            metadata={"source": "test.pdf", "file_type": ".pdf"},
        )
        assert doc.text == "Hello world"
        assert doc.metadata["source"] == "test.pdf"

    def test_default_metadata(self):
        """Default metadata is an empty dict."""
        doc = LoadedDocument(text="test")
        assert doc.metadata == {}


class TestTextLoader:
    """Tests for the plain text loader."""

    def test_nonexistent_file(self):
        """Non-existent files return an empty list."""
        loader = TextLoader()
        result = loader.load(Path("no_existe.txt"))
        assert result == []


class TestCodeLoader:
    """Tests for the code loader."""

    def test_function_extraction_python(self):
        """Detects Python functions correctly."""
        funcs = CodeLoader._extract_function_names(
            "def hello():\n    pass\ndef world(x):\n    return x",
            "python",
        )
        assert "hello" in funcs
        assert "world" in funcs

    def test_class_extraction_python(self):
        """Detects Python classes correctly."""
        classes = CodeLoader._extract_class_names(
            "class MyModel(nn.Module):\n    pass",
            "python",
        )
        assert "MyModel" in classes
