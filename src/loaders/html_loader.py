"""
html_loader.py — Text extractor for HTML files.

Uses BeautifulSoup to parse the HTML and extract only the visible text,
removing tags, scripts, styles, and other non-textual elements.

When is it used?
    In your MADI folder, there are some HTML files (like IntroductionR.html
    from DataScience). These are usually documents rendered from
    RMarkdown or Jupyter exported to HTML.

Strategy:
    1. Parse the HTML with BeautifulSoup + lxml
    2. Remove <script>, <style>, <head>, and other non-visible elements
    3. Extract visible text with get_text()
    4. Attempt to capture the <title> as metadata

Limitations:
    - DOES NOT render JavaScript (static HTML files only)
    - Code inside <pre>/<code> is extracted as plain text
"""

from pathlib import Path

from ..utils import get_logger
from .base_loader import BaseLoader, LoadedDocument

logger = get_logger(__name__)


class HtmlLoader(BaseLoader):
    """
    Loader for HTML files.

    Extracts visible text by removing markup, scripts, and styles.
    """

    # Tags to completely remove (they don't provide useful text)
    TAGS_TO_REMOVE = [
        "script", "style", "head", "meta", "link",
        "noscript", "nav", "footer", "header",
    ]

    def load(
        self,
        file_path: Path,
        data_root: Path | None = None,
    ) -> list[LoadedDocument]:
        """
        Extracts visible text from an HTML file.

        Args:
            file_path: Absolute path to the HTML file.
            data_root: Path to the MADI/ folder.

        Returns:
            List containing a single LoadedDocument with the extracted text.
        """
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            logger.error(
                "beautifulsoup4 is not installed. "
                "Run: pip install beautifulsoup4 lxml"
            )
            return []

        documents: list[LoadedDocument] = []

        try:
            # Read the HTML file
            try:
                html_content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                html_content = file_path.read_text(encoding="latin-1")

            if not html_content.strip():
                return []

            # Parse with BeautifulSoup
            soup = BeautifulSoup(html_content, "lxml")

            # Capture the title before removing tags
            title = soup.title.string.strip() if soup.title and soup.title.string else None

            # Remove tags that don't provide text
            for tag_name in self.TAGS_TO_REMOVE:
                for tag in soup.find_all(tag_name):
                    tag.decompose()

            # Extract visible text
            # separator="\n" to maintain separation between paragraphs
            text = soup.get_text(separator="\n", strip=True)

            if not text.strip():
                logger.debug("HTML with no visible text: %s", file_path.name)
                return []

            # Build metadata
            metadata = self._build_base_metadata(file_path, data_root)
            if title:
                metadata["title"] = title

            documents.append(
                LoadedDocument(text=text.strip(), metadata=metadata)
            )

            logger.info(
                "Processed HTML: %s (title: %s)",
                file_path.name,
                title or "no title",
            )

        except Exception as e:
            logger.error(
                "Error processing HTML %s: %s", file_path.name, e
            )

        return documents
