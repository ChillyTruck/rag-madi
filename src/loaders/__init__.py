# src/loaders/__init__.py

from .base_loader import BaseLoader, LoadedDocument
from .pdf_loader import PdfLoader
from .pptx_loader import PptxLoader
from .docx_loader import DocxLoader
from .ipynb_loader import IpynbLoader
from .code_loader import CodeLoader
from .text_loader import TextLoader
from .html_loader import HtmlLoader

# Extension → loader map.
# Used by the pipeline to automatically choose the correct loader.
LOADER_MAP: dict[str, type[BaseLoader]] = {
    ".pdf": PdfLoader,
    ".pptx": PptxLoader,
    ".docx": DocxLoader,
    ".ipynb": IpynbLoader,
    ".py": CodeLoader,
    ".R": CodeLoader,       # R scripts are treated the same as Python
    ".r": CodeLoader,       # Support for lowercase .r
    ".txt": TextLoader,
    ".tex": TextLoader,     # LaTeX is treated as plain text
    ".html": HtmlLoader,
}


def get_loader(extension: str) -> type[BaseLoader] | None:
    """
    Returns the appropriate loader class for a file extension.

    Args:
        extension: Extension with dot (e.g. ".pdf", ".ipynb")

    Returns:
        Corresponding loader class, or None if the extension is not supported.

    Example:
        >>> LoaderClass = get_loader(".pdf")
        >>> loader = LoaderClass()
        >>> docs = loader.load(Path("tema1.pdf"))
    """
    return LOADER_MAP.get(extension)


__all__ = [
    "BaseLoader",
    "LoadedDocument",
    "PdfLoader",
    "PptxLoader",
    "DocxLoader",
    "IpynbLoader",
    "CodeLoader",
    "TextLoader",
    "HtmlLoader",
    "LOADER_MAP",
    "get_loader",
]
