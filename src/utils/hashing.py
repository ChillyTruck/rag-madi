"""
hashing.py — File change detection using hashing.

This module allows detecting if a source document has changed since
the last time it was processed, avoiding unnecessary reprocessing.

Flow:
    1. When processing a file (ingest.py), its MD5 hash is calculated
       and saved alongside the extracted text.
    2. In subsequent runs, the hash is recalculated and compared
       with the saved one.
    3. If they match → the file hasn't changed → it's skipped.
    4. If they differ → the file changed → it's reprocessed.

Why MD5 and not SHA-256?
    MD5 is ~2x faster and for change detection (not security)
    it is more than enough. We aren't verifying cryptographic integrity,
    just comparing "did the file change?".
"""

import hashlib
import json
from pathlib import Path

# Block read size (8 KB).
# Reading the entire file at once would consume a lot of memory with large PDFs.
_BLOCK_SIZE = 8192


def file_hash(file_path: Path) -> str:
    """
    Calculates the MD5 hash of a file.

    Reads the file in 8 KB blocks to avoid loading everything into memory
    (important for PDFs of several dozen MB).

    Args:
        file_path: Absolute path to the file.

    Returns:
        str: Hexadecimal MD5 hash of the file (32 characters).

    Raises:
        FileNotFoundError: If the file does not exist.

    Example:
        >>> file_hash(Path("MADI/MachineLearning/topic1.pdf"))
        'a3f2b8c1d4e5f6a7b8c9d0e1f2a3b4c5'
    """
    hasher = hashlib.md5()
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "rb") as f:
        while True:
            block = f.read(_BLOCK_SIZE)
            if not block:
                break
            hasher.update(block)

    return hasher.hexdigest()


def has_file_changed(file_path: Path, hash_registry: dict[str, str]) -> bool:
    """
    Checks if a file has changed by comparing its current hash
    with the last registered hash.

    Args:
        file_path: Absolute path to the file to check.
        hash_registry: Metadata dictionary {relative_path: md5_hash} with
                       hashes from the last run.

    Returns:
        bool: True if the file is new or has changed, False otherwise.

    Example:
        >>> registry = load_hash_registry()
        >>> has_file_changed(Path("MADI/ML/topic1.pdf"), registry)
        True   # → new file, needs processing
    """
    key = str(file_path)
    current_hash = file_hash(file_path)
    return hash_registry.get(key) != current_hash


def load_hash_registry(registry_path: Path) -> dict[str, str]:
    """
    Loads the hash registry from a JSON file.

    The registry is saved in artifacts/hash_registry.json and contains
    the hashes of all files processed in the last execution.

    Args:
        registry_path: Path to the registry JSON file.

    Returns:
        dict: Dictionary {file_path: md5_hash}.
              Empty if the file doesn't exist (first run).
    """
    if not registry_path.exists():
        return {}

    with open(registry_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_hash_registry(registry: dict[str, str], registry_path: Path) -> None:
    """
    Saves the hash registry to a JSON file.

    Args:
        registry: Dictionary {file_path: md5_hash} to save.
        registry_path: Path where to save the JSON file.
    """
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
