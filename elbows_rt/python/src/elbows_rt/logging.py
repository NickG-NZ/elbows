"""Forward Python logging records into a node's diagnostic stream."""

import logging
import traceback

from ._rt import Node


class NodeHandler(logging.Handler):
    """Attach to a Python logger; use ``extra={"fields": {...}}`` for structured values.

    The node must be used on its creating thread, as with all rt-node Python APIs.
    This handler does not install itself globally or change existing stderr handlers.
    """

    def __init__(self, node: Node, level: int = logging.NOTSET) -> None:
        super().__init__(level)
        self.node = node

    def emit(self, record: logging.LogRecord) -> None:
        try:
            fields = dict(getattr(record, "fields", {}))
            fields.update(pathname=record.pathname, lineno=record.lineno)
            if record.exc_info:
                fields["exception"] = "".join(traceback.format_exception(*record.exc_info))
            if record.levelno >= logging.ERROR:
                severity = "error"
            elif record.levelno >= logging.WARNING:
                severity = "warn"
            elif record.levelno >= logging.INFO:
                severity = "info"
            else:
                severity = "debug"
            self.node.log(severity, record.getMessage(), target=record.name, fields=fields)
        except Exception:  # noqa: BLE001 - logging handlers route failures through handleError.
            self.handleError(record)
