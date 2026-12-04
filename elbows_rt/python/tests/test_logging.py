"""Python logging forwards messages, structured fields and exceptions to the node API."""

import logging
from unittest.mock import Mock

from elbows_rt.logging import NodeHandler


def test_handler_preserves_fields_and_exception():
    node = Mock()
    handler = NodeHandler(node)
    logger = logging.Logger("policy.inference", level=logging.DEBUG)  # noqa: LOG001 - isolated test logger.
    logger.addHandler(handler)
    logger.warning("Inference took %s ms", 182, extra={"fields": {"duration_ms": 182}})
    args, kwargs = node.log.call_args
    assert args == ("warn", "Inference took 182 ms")
    assert kwargs["target"] == "policy.inference"
    assert kwargs["fields"]["duration_ms"] == 182
    try:
        raise ValueError("bad prediction")
    except ValueError:
        logger.exception("Prediction failed")
    args, kwargs = node.log.call_args
    assert args == ("error", "Prediction failed")
    assert "ValueError: bad prediction" in kwargs["fields"]["exception"]


def test_handler_routes_publish_failures_to_logging_error_handler():
    node = Mock()
    node.log.side_effect = RuntimeError("disconnected")
    handler = NodeHandler(node)
    handler.handleError = Mock()
    record = logging.LogRecord("policy", logging.INFO, __file__, 1, "hello", (), None)
    handler.emit(record)
    handler.handleError.assert_called_once_with(record)
