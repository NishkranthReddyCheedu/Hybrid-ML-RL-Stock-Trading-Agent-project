"""Logging setup. Use ``get_logger(__name__)`` instead of ``print``."""

from __future__ import annotations

import logging
import re
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

# Redact anything that looks like a credential before it reaches a log sink.
_SECRET_PATTERN = re.compile(
    r"(?i)((?:api[_-]?key|secret|token|password|authorization)\s*[=:]\s*)([^\s,;'\"]+)"
)


class RedactSecretsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub(r"\1***", record.msg)
        return True


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    for handler in handlers:
        handler.addFilter(RedactSecretsFilter())
    logging.basicConfig(level=level, format=_FORMAT, handlers=handlers, force=True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
