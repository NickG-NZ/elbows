"""Persistent storage and cleanup for trained policies and eval example configs.

Backends mirror `Ledger` (selected by $AR_LEDGER):
  local (default) -> autoresearch/.artifacts/<task>/<run_id>/seed_<k>/{policy.pt, examples.json}
                     in the main worktree, shared across all git worktrees on this machine.
  modal           -> Modal Volume "autoresearch-cache" under /artifacts/<task>/<run_id>/seed_<k>/
                     (persisted directly from the GPU container when using the Modal backend).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .ledger import HIDDEN, Ledger, _main_worktree
from .task import REPO_ROOT

LOCAL_DIR = _main_worktree() / "autoresearch" / ".artifacts"
MODAL_VOLUME = "autoresearch-cache"
MODAL_PREFIX = "artifacts"
BAD_STATUSES = frozenset({"discard", "crash", "timeout", "infra", "rejected"})


@dataclass
class PruneResult:
    removed: list[tuple[str, str, str, int]] = field(default_factory=list)  # (run_id, status, commit, bytes)
    kept: list[str] = field(default_factory=list)
    bytes_freed: int = 0


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _safe_meta(meta: dict) -> dict:
    """Strip held-out fields before writing metadata where agents could read it."""
    return {k: v for k, v in meta.items() if k != HIDDEN}


def _relative_ref(path: Path) -> str:
    try:
        return str(path.relative_to(_main_worktree()))
    except ValueError:
        try:
            return str(path.relative_to(REPO_ROOT))
        except ValueError:
            return str(path)


class ArtifactStore:
    def __init__(self, task: str, backend: str | None = None, local_dir: Path | None = None):
        self.task = task
        self.backend = backend or os.environ.get("AR_LEDGER", "local")
        if self.backend not in ("local", "modal"):
            raise ValueError(f"unknown AR_LEDGER backend {self.backend!r}")
        self.local_dir = local_dir or LOCAL_DIR

    def _volume(self):
        import modal

        return modal.Volume.from_name(MODAL_VOLUME, create_if_missing=True)

    def task_dir(self) -> Path:
        return self.local_dir / self.task

    def run_dir(self, run_id: str) -> Path:
        return self.task_dir() / run_id

    def save_local(
        self,
        run_id: str,
        per_seed: dict[int, dict[str, bytes]],
        meta: dict | None = None,
    ) -> Path | None:
        if not per_seed:
            return None
        dest = self.run_dir(run_id)
        dest.mkdir(parents=True, exist_ok=True)
        for seed, files in sorted(per_seed.items()):
            seed_dir = dest / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            for name, data in sorted(files.items()):
                (seed_dir / name).write_bytes(data)
        if meta is not None:
            (dest / "meta.json").write_text(json.dumps(_safe_meta(meta), indent=2) + "\n")
        return dest

    def save(
        self,
        run_id: str,
        per_seed: dict[int, dict[str, bytes]],
        meta: dict | None = None,
        *,
        already_on_volume: bool = False,
    ) -> str | None:
        if not per_seed:
            return None
        local_path = self.save_local(run_id, per_seed, meta)
        if self.backend == "local":
            return _relative_ref(local_path) if local_path is not None else None
        remote_root = f"{MODAL_PREFIX}/{self.task}/{run_id}"
        if local_path is not None:
            vol = self._volume()
            with vol.batch_upload(force=True) as batch:
                if already_on_volume:
                    meta_path = local_path / "meta.json"
                    if meta_path.is_file():
                        batch.put_file(str(meta_path), f"{remote_root}/meta.json")
                else:
                    batch.put_directory(str(local_path), remote_root)
        return f"modal://{MODAL_VOLUME}/{remote_root}"

    def list_runs(self) -> list[str]:
        if self.backend == "local":
            root = self.task_dir()
            if not root.is_dir():
                return []
            return sorted(p.name for p in root.iterdir() if p.is_dir())
        vol = self._volume()
        prefix = f"{MODAL_PREFIX}/{self.task}"
        try:
            entries = vol.listdir(prefix)
        except Exception:  # noqa: BLE001 - directory may not exist yet on a fresh volume
            return []
        return sorted(Path(e.path).name for e in entries if e.path.rstrip("/") != prefix)

    def delete(self, run_id: str) -> int:
        if self.backend == "local":
            path = self.run_dir(run_id)
            if not path.exists():
                return 0
            size = _dir_size(path)
            shutil.rmtree(path)
            return size
        vol = self._volume()
        vol.remove_file(f"{MODAL_PREFIX}/{self.task}/{run_id}", recursive=True)
        local_path = self.run_dir(run_id)
        if local_path.exists():
            size = _dir_size(local_path)
            shutil.rmtree(local_path)
            return size
        return 0

    def prune(
        self,
        ledger: Ledger,
        *,
        metric: str,
        goal: str,
        best_only: bool = False,
        lane: str | None = None,
        dry_run: bool = False,
    ) -> PruneResult:
        """Delete stored artifacts for bad runs (`discard`, `crash`, `timeout`, `infra`, `rejected`).

        With `best_only=True`, also delete superseded `keep` runs while preserving each lane's best kept run
        (and any non-inner runs such as `promote`). Runs not present in the ledger are left untouched.
        """
        runs_by_id = {r["id"]: r for r in ledger.runs(profile=None)}
        best_ids: set[str] = set()
        if best_only:
            lanes = sorted({r["lane"] for r in runs_by_id.values() if "lane" in r})
            for name in lanes:
                best = ledger.best(metric, goal, name)
                if best is not None:
                    best_ids.add(best["id"])

        result = PruneResult()
        for run_id in self.list_runs():
            rec = runs_by_id.get(run_id)
            if rec is None:
                result.kept.append(run_id)
                continue
            if lane is not None and rec.get("lane") != lane:
                result.kept.append(run_id)
                continue
            status = rec.get("status", "")
            is_bad = status in BAD_STATUSES
            is_superseded = best_only and status == "keep" and run_id not in best_ids
            if is_bad or is_superseded:
                size = _dir_size(self.run_dir(run_id)) if self.run_dir(run_id).exists() else 0
                if not dry_run:
                    size = self.delete(run_id)
                result.removed.append((run_id, status, rec.get("commit", ""), size))
                result.bytes_freed += size
            else:
                result.kept.append(run_id)
        return result
