"""
ingest.py — Extracts text from all documents in MADI/.

Reads each supported file using the appropriate loader, cleans the
extracted text, and saves it in artifacts/extracted/ as JSON.

Uses MD5 hash-based incremental detection: only reprocesses files
that have changed since the last run.

Usage:
    python scripts/ingest.py              # Incremental (changes only)
    python scripts/ingest.py --force      # Force full reprocessing

Result:
    artifacts/extracted/
    ├── MachineLearning/
    │   ├── topic1.json
    │   ├── practice_rf.json
    │   └── ...
    ├── DeepLearning/
    │   └── ...
    └── ...
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline
from src.utils import get_logger

logger = get_logger(__name__)


def main():
    """Executes document ingestion."""
    parser = argparse.ArgumentParser(
        description="Extracts text from MADI documents"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reprocessing of all files (ignore cache)",
    )
    args = parser.parse_args()

    try:
        from rich.console import Console

        console = Console()
        console.print("\n[bold cyan]MADI-RAG Ingestion[/bold cyan]")
        if args.force:
            console.print("[yellow]Forced mode: reprocessing all files[/yellow]")
        console.print()
    except ImportError:
        print("\nMADI-RAG Ingestion")
        if args.force:
            print("Forced mode: reprocessing all files")
        print()

    pipeline = RAGPipeline()
    documents = pipeline.ingest(force=args.force)

    # Summary
    print(f"\n{'='*50}")
    print(f"Ingestion completed")
    print(f"Extracted documents: {len(documents)}")
    print(f"Results saved in: artifacts/extracted/")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
