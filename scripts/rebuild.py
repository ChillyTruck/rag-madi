"""
rebuild.py — Rebuilds the entire pipeline from scratch.

Deletes all generated artifacts (extractions, chunks, index)
and re-runs the full pipeline: ingestion → chunking → indexing.

Usage:
    python scripts/rebuild.py

When to use it?
    - If you change chunking configuration (chunk_size, chunk_overlap)
    - If you change the embeddings model
    - If you suspect something is corrupt
    - If you add many new documents to MADI/

⚠️  This script DELETES existing artifacts. It is safe because
    original documents in MADI/ are never modified.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline
from src.utils.paths import get_artifacts_dir, get_logs_dir
from src.utils import get_logger

logger = get_logger(__name__)


def main():
    """Rebuilds the entire pipeline."""

    print("\n  FULL REBUILD")
    print("This will delete all generated artifacts and rebuild the index.")
    print("Original documents in MADI/ are NOT modified.\n")

    response = input("Continue? (y/n): ").strip().lower()
    if response not in ("y", "yes", "s", "si", "sí"):
        print("Cancelled.\n")
        return

    # 1. Clean artifacts
    artifacts_dir = get_artifacts_dir()
    if artifacts_dir.exists():
        print(f"\n  Deleting artifacts: {artifacts_dir}")
        shutil.rmtree(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 2. Run full pipeline
    print("\n Rebuilding full pipeline...\n")
    pipeline = RAGPipeline()

    print(" Phase 1: Document ingestion...")
    documents = pipeline.ingest(force=True)

    print(f"\n Phase 2: Building index ({len(documents)} documents)...")
    pipeline.build_index(documents=documents)

    print(f"\n{'='*50}")
    print(f" Rebuild completed")
    print(f"   Processed documents: {len(documents)}")
    print(f"   Artifacts in: {artifacts_dir}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
