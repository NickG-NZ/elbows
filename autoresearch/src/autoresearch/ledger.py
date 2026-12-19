"""Shared, append-only experiment ledger.

Every run (and every claim of an idea about to be tried) is one JSON record. Parallel lanes read
each other's records to avoid duplicate work and to borrow wins.

Backends, picked by $AR_LEDGER:
  local (default) -> autoresearch/.ledger/<task>.jsonl in the main worktree, shared by every git worktree of the
                     repo on this machine (local lanes)
  modal           -> a Modal Dict named "autoresearch-ledger" (shared across cloud sessions)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from .task import REPO_ROOT


def _main_worktree() -> Path:
    """The repo's main worktree, so that lanes in other worktrees on this machine share one ledger."""
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return REPO_ROOT
    return Path(common).parent


LOCAL_DIR = _main_worktree() / "autoresearch" / ".ledger"
MODAL_DICT = "autoresearch-ledger"

# Fields never shown to agents by default (held-out metrics live here).
HIDDEN = "hidden"


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


class Ledger:
    def __init__(self, task: str, backend: str | None = None):
        self.task = task
        self.backend = backend or os.environ.get("AR_LEDGER", "local")
        if self.backend not in ("local", "modal"):
            raise ValueError(f"unknown AR_LEDGER backend {self.backend!r}")

    def _dict(self):
        import modal

        return modal.Dict.from_name(MODAL_DICT, create_if_missing=True)

    def append(self, rec: dict) -> dict:
        rec = {"id": new_id(), "task": self.task, "ts": time.time(), **rec}
        if self.backend == "local":
            LOCAL_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOCAL_DIR / f"{self.task}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        else:
            self._dict()[f"{self.task}/{rec['id']}"] = rec
        return rec

    def records(self) -> list[dict]:
        if self.backend == "local":
            p = LOCAL_DIR / f"{self.task}.jsonl"
            recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
        else:
            d = self._dict()
            prefix = f"{self.task}/"
            recs = [v for k, v in d.items() if k.startswith(prefix)]
        return sorted(recs, key=lambda r: r["ts"])

    def runs(self, lane: str | None = None, profile: str | None = "proxy") -> list[dict]:
        return [
            r
            for r in self.records()
            if r.get("kind") == "run"
            and (lane is None or r.get("lane") == lane)
            and (profile is None or r.get("profile") == profile)
        ]

    def best(self, metric: str, goal: str, lane: str | None = None, setting: dict | None = None) -> dict | None:
        """The best kept run, among those with `setting` (e.g. the proxy's budget and seeds) when given: results under
        another budget aren't comparable."""
        kept = [
            r
            for r in self.runs(lane, profile=None)
            if r.get("status") == "keep"
            and metric in r.get("metrics", {})
            and all(r.get(key) == value for key, value in (setting or {}).items())
        ]
        if not kept:
            return None
        pick = max if goal == "max" else min
        return pick(kept, key=lambda r: r["metrics"][metric])
