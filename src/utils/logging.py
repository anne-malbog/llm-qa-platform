"""
Application logging setup, configured from config/settings.yaml (logging.*).
"""

import logging
from pathlib import Path
from typing import Optional

_CONFIGURED = False


def configure_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Configure the shared "llm_qa_platform" logger with a console handler
    and an optional file handler. Idempotent — safe to call from multiple
    entry points (app.py, tests, scripts) without duplicating handlers.
    """
    logger = logging.getLogger("llm_qa_platform")

    global _CONFIGURED
    if _CONFIGURED:
        logger.setLevel(level.upper())
        return logger

    logger.setLevel(level.upper())
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    _CONFIGURED = True
    return logger
