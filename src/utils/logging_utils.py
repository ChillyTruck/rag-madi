"""
logging_utils.py — Centralized logging system.

Configures a logger that writes simultaneously to:
    1. **Console** (terminal) — with colors and readable format
    2. **File** (logs/madi_rag.log) — with full timestamps for debugging

Why a custom logging module?
    Python has built-in logging, but configuring it well in each script
    is tedious. This module offers `get_logger(name)` which returns a
    logger already configured and ready to use.

Usage:
    from src.utils import get_logger

    logger = get_logger(__name__)
    logger.info("Processing file: %s", file)
    logger.warning("Chunk too small, discarded")
    logger.error("Could not read: %s", path)
"""

import logging
import sys
from pathlib import Path

from .paths import get_logs_dir, get_config

# Flag to avoid configuring logging more than once
_logging_configured = False


def setup_logging() -> None:
    """
    Configures the global logging system.

    - Reads the log level from config/settings.yaml (default: INFO)
    - Creates a handler for console (short format)
    - Creates a handler for file (detailed format with timestamps)
    - Only runs once (subsequent calls are ignored)

    Automatically called the first time get_logger() is used,
    but can also be called explicitly at the beginning of a script.
    """
    global _logging_configured
    if _logging_configured:
        return

    # Read configuration
    try:
        config = get_config()
        log_level = config.get("log_level", "INFO").upper()
        log_file = config.get("log_file", "logs/madi_rag.log")
    except FileNotFoundError:
        log_level = "INFO"
        log_file = "logs/madi_rag.log"

    # Create logs directory
    logs_dir = get_logs_dir()
    log_path = logs_dir / Path(log_file).name

    # Configure the project root logger
    root_logger = logging.getLogger("madi_rag")
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))

    # Avoid duplicating handlers if called multiple times
    if root_logger.handlers:
        return

    # --- Console Handler ---
    # Short and readable format for the terminal
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level, logging.INFO))
    console_format = logging.Formatter(
        fmt="%(levelname)-8s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_format)

    # --- File Handler ---
    # Full format with timestamp for post-analysis debugging
    file_handler = logging.FileHandler(
        log_path, mode="a", encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)  # File always captures everything
    file_format = logging.Formatter(
        fmt="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_format)

    # Add handlers
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    _logging_configured = True


def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger for the specified module.

    The logger is a child of 'madi_rag', so it inherits the handler
    configuration (console + file) without needing further setup.

    Args:
        name: Module name (usually __name__ is passed).

    Returns:
        logging.Logger: Logger ready to use.

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("File processed: topic1.pdf")
        INFO     │ File processed: topic1.pdf
    """
    setup_logging()

    # Use the module name as a child of madi_rag
    # Example: "src.loaders.pdf_loader" → "madi_rag.src.loaders.pdf_loader"
    return logging.getLogger(f"madi_rag.{name}")
