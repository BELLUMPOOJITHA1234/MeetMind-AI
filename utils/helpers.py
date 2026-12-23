"""General-purpose helper functions for file I/O, logging, and text stats."""

import logging
from pathlib import Path


def configure_logging(log_format: str, level: str = "INFO") -> None:
    """Configure root application logging safely without duplicating handlers."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(level=numeric_level, format=log_format)
    else:
        root_logger.setLevel(numeric_level)


def load_text_file(file_path: Path | str, encoding: str = "utf-8") -> str:
    """Read and return the contents of a UTF-8 text file with clear errors.

    Args:
        file_path: Path to the target text file.
        encoding: File text encoding (defaults to ``utf-8``).

    Returns:
        Full text content of the file.

    Raises:
        FileNotFoundError: If the target file does not exist.
        RuntimeError: If the file cannot be read or decoded.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")

    try:
        return path.read_text(encoding=encoding)
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Failed to decode '{path}' using {encoding}: {exc}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to read '{path}': {exc}") from exc


def get_basic_text_stats(text: str) -> dict[str, int]:
    """Compute basic descriptive statistics for a raw transcript string."""
    if not text:
        return {"lines": 0, "non_empty_lines": 0, "words": 0, "characters": 0}

    lines = text.splitlines()
    non_empty_lines = [line for line in lines if line.strip()]
    return {
        "lines": len(lines),
        "non_empty_lines": len(non_empty_lines),
        "words": len(text.split()),
        "characters": len(text),
    }
