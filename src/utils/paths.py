"""
paths.py — Centralized project path management.

This module resolves ALL paths needed by the system, starting from
the project root (madi-rag/) and the configuration in settings.yaml.

Main functions:
    - get_project_root()  → Absolute path of madi-rag/
    - get_config()        → Dictionary with configuration from settings.yaml
    - get_data_root()     → Absolute path to MADI/ folder
    - get_artifacts_dir() → Absolute path to artifacts/
    - get_extracted_dir() → Absolute path to artifacts/extracted/
    - get_chunks_dir()    → Absolute path to artifacts/chunks/
    - get_index_dir()     → Absolute path to artifacts/index/
    - get_logs_dir()      → Absolute path to logs/

Why centralize paths?
    In a project with multiple scripts and modules, each one needs
    to access files in different locations. If each script calculates
    its own paths, they are easy to break when running from a
    different directory. This module ensures that all paths
    are absolute and consistent, regardless of where the
    script is executed.
"""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def get_project_root() -> Path:
    """
    Returns the absolute path to the project root (madi-rag/).

    Works by going up from this file's location:
        src/utils/paths.py → src/utils/ → src/ → madi-rag/

    Returns:
        Path: Absolute path to the madi-rag/ directory.
    """
    return Path(__file__).resolve().parent.parent.parent


def get_config() -> dict[str, Any]:
    """
    Reads and returns the configuration from config/settings.yaml.

    Environment variables (from .env) can override some
    YAML configuration values:
        - MADI_DATA_ROOT  → overrides config["data_root"]
        - OLLAMA_BASE_URL → overrides config["llm_base_url"]
        - LOG_LEVEL       → overrides config["log_level"]

    Returns:
        dict: Full project configuration.

    Raises:
        FileNotFoundError: If config/settings.yaml does not exist.
    """
    root = get_project_root()

    # Load environment variables from .env (if it exists)
    env_path = root / ".env"
    load_dotenv(env_path)

    # Read YAML
    config_path = root / "config" / "settings.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Override with environment variables if they exist
    if os.getenv("MADI_DATA_ROOT"):
        config["data_root"] = os.getenv("MADI_DATA_ROOT")
    if os.getenv("OLLAMA_BASE_URL"):
        config["llm_base_url"] = os.getenv("OLLAMA_BASE_URL")
    if os.getenv("LOG_LEVEL"):
        config["log_level"] = os.getenv("LOG_LEVEL")

    return config


def get_data_root() -> Path:
    """
    Returns the absolute path to the MADI/ folder containing the source documents.

    Resolves the relative path from config/settings.yaml with respect to the
    project root. For example, if data_root is "../MADI" and the project
    is in playground/madi-rag/, it returns playground/MADI/.

    Returns:
        Path: Absolute path to the source documents folder.

    Raises:
        FileNotFoundError: If the MADI/ folder does not exist.
    """
    config = get_config()
    root = get_project_root()
    data_root = (root / config["data_root"]).resolve()

    if not data_root.exists():
        raise FileNotFoundError(
            f"Data folder not found: {data_root}\n"
            f"Check 'data_root' in config/settings.yaml"
        )

    return data_root


def get_artifacts_dir() -> Path:
    """
    Returns the absolute path to the generated artifacts directory.
    Creates it if it does not exist.

    Returns:
        Path: Path to artifacts/
    """
    path = get_project_root() / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_extracted_dir() -> Path:
    """
    Returns the path to the extracted text directory.
    Creates it if it does not exist.

    Returns:
        Path: Path to artifacts/extracted/
    """
    path = get_artifacts_dir() / "extracted"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_chunks_dir() -> Path:
    """
    Returns the path to the generated chunks directory.
    Creates it if it does not exist.

    Returns:
        Path: Path to artifacts/chunks/
    """
    path = get_artifacts_dir() / "chunks"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_index_dir() -> Path:
    """
    Returns the path to the vector index directory (ChromaDB).
    Creates it if it does not exist.

    Returns:
        Path: Path to artifacts/index/
    """
    path = get_artifacts_dir() / "index"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_logs_dir() -> Path:
    """
    Returns the path to the logs directory.
    Creates it if it does not exist.

    Returns:
        Path: Path to logs/
    """
    path = get_project_root() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path
