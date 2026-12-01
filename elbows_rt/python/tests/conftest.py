"""These tests need the Rust bindings, built only with `uv sync --extra robot`; without them they are skipped."""

import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("elbows_rt") else ["test_*.py"]
