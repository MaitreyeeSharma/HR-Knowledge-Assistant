import json
import logging
import sys

from hr_assistant.logging_config import (
    PACKAGE_LOGGER,
    JsonFormatter,
    configure_logging,
    request_id_var,
)


def make_record(**extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        "hr_assistant.test", logging.INFO, __file__, 1, "hello %s", ("world",), None
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_formats_json_with_extras_and_request_id() -> None:
    token = request_id_var.set("req-1")
    try:
        output = JsonFormatter().format(make_record(status_code=200, duration_ms=1.5))
    finally:
        request_id_var.reset(token)

    payload = json.loads(output)
    assert payload["message"] == "hello world"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "hr_assistant.test"
    assert payload["request_id"] == "req-1"
    assert payload["status_code"] == 200
    assert payload["duration_ms"] == 1.5
    assert "args" not in payload
    assert payload["timestamp"].endswith("+00:00")


def test_formats_exceptions() -> None:
    try:
        raise RuntimeError("broken")
    except RuntimeError:
        record = make_record()
        record.exc_info = sys.exc_info()

    payload = json.loads(JsonFormatter().format(record))
    assert "request_id" not in payload
    assert "RuntimeError: broken" in payload["exception"]


def test_configure_logging_is_idempotent() -> None:
    logger = logging.getLogger(PACKAGE_LOGGER)
    before = len(logger.handlers)

    configure_logging("DEBUG")
    configure_logging("WARNING")

    assert len(logger.handlers) <= before + 1
    assert logger.level == logging.WARNING
