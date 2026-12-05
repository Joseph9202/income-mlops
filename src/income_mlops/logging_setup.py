"""Centralised logging configuration.

Every entry point (CLI scripts and the API) calls :func:`setup_logging` once, so the project
never uses ``print`` and the API can emit structured JSON logs without extra dependencies.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# Attributes present on every LogRecord; anything else was added by the caller via `extra=`.
_RESERVED_ATTRS = frozenset(
    {*logging.LogRecord("", 0, "", 0, "", None, None).__dict__, "message", "asctime", "taskName"}
)


class JsonFormatter(logging.Formatter):
    """Format records as single-line JSON, including any ``extra`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise a log record to a JSON string."""
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extras = {k: v for k, v in record.__dict__.items() if k not in _RESERVED_ATTRS}
        payload.update(extras)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO", *, json_format: bool = False) -> None:
    """Configure the root logger idempotently.

    Args:
        level: Minimum level name, e.g. ``"INFO"`` or ``"DEBUG"``.
        json_format: Emit structured JSON instead of human-readable lines.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_format else logging.Formatter(LOG_FORMAT))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    # Third-party loggers are noisy at INFO; keep the project's own output readable.
    for noisy in ("matplotlib", "mlflow", "optuna", "urllib3", "git"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger.

    Args:
        name: Usually ``__name__``.
    """
    return logging.getLogger(name)
