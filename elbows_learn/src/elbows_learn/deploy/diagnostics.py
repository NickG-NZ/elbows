"""Scoped terminal and node diagnostics for a policy node's main thread."""

import logging
from collections.abc import Generator
from contextlib import contextmanager

from elbows_rt.logging import NodeHandler

from elbows_rt import Node


@contextmanager
def policy_diagnostics(node: Node, logger_name: str, label: str) -> Generator[logging.Logger, None, None]:
    """Log to the terminal (prefixed with `label`) and the node's diagnostics for one run, attaching the node
    without retaining it or duplicating handlers on later runs."""
    logger = logging.getLogger(logger_name)
    previous_level, previous_propagate = logger.level, logger.propagate
    node_handler = NodeHandler(node)
    terminal = logging.StreamHandler()
    terminal.setFormatter(logging.Formatter(f"{label} %(levelname)s: %(message)s"))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(node_handler)
    logger.addHandler(terminal)
    try:
        yield logger
    finally:
        for handler in (node_handler, terminal):
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
