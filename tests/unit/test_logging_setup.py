"""Tests for the logging configuration."""

from __future__ import annotations

import json
import logging

from income_mlops.logging_setup import JsonFormatter, get_logger, setup_logging


def _record(**extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="income_mlops.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="scored %d rows",
        args=(3,),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_emits_valid_json() -> None:
    payload = json.loads(JsonFormatter().format(_record()))
    assert payload["message"] == "scored 3 rows"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "income_mlops.test"
    assert "timestamp" in payload


def test_json_formatter_includes_extra_fields() -> None:
    payload = json.loads(JsonFormatter().format(_record(request_id="abc-123")))
    assert payload["request_id"] == "abc-123"


def test_setup_logging_is_idempotent() -> None:
    setup_logging()
    setup_logging(level="DEBUG")
    root = logging.getLogger()
    assert len(root.handlers) == 1
    assert root.level == logging.DEBUG
    logging.shutdown()


def test_get_logger_returns_named_logger() -> None:
    assert get_logger("income_mlops.x").name == "income_mlops.x"
