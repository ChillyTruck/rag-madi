"""
build_index.py — Builds the vector index in ChromaDB.

Reads extracted documents, chunks them, generates embeddings
with BGE-M3 and stores them in ChromaDB.

Requires:
    - Having run scripts/ingest.py previously
    - Does not need Ollama (only uses sentence-transformers)

Usage:
    python scripts/build_index.py

Note:
    The first run will download the BGE-M3 embeddings model
    (~2.2 GB). This may take several minutes depending on your
    internet connection. Subsequent runs will use the cache.

Result:
    artifacts/index/   → Persistent ChromaDB database
    artifacts/chunks/  → Chunks in JSONL format (for inspection)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline
from src.utils import get_logger

logger = get_logger(__name__)


def main():
    """Builds the vector index."""
    try:
        from rich.console import Console

        console = Console()
        console.print("\n[bold cyan]MADI-RAG Build Index[/bold cyan]")
        console.print(
            "[dim]Generating embeddings and indexing in ChromaDB...[/dim]\n"
        )
    except ImportError:
        print("\nMADI-RAG Build Index")
        print("Generating embeddings and indexing in ChromaDB...\n")

    pipeline = RAGPipeline()
    pipeline.build_index()

    print(f"\n{'='*50}")
    print(f"Index built successfully")
    print(f"Location: artifacts/index/")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
