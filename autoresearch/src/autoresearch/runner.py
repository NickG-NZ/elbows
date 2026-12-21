"""Execute one experiment: train under a fixed time budget, then evaluate with frozen code.

The protocol between harness and task is deliberately tiny:
  * env in:  AR_SEED, AR_TIME_BUDGET (seconds), AR_CACHE_DIR, AR_OUT_DIR
  * eval only: AR_HOLDOUT_SALT, AR_HIDDEN_METRICS_FILE (never given to the train step)
  * stdout:  lines `METRIC <name>=<float>` are the visible metrics
  * hidden:  eval writes JSON {name: float} to $AR_HIDDEN_METRICS_FILE (held-out results)
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import statistics
import subprocess
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

METRIC_RE = re.compile(r"^METRIC\s+([A-Za-z0-9_.-]+)=([-+0-9.eE]+|nan|inf|-inf)\s*$", re.MULTILINE)
SKIP = {"artifacts", ".venv", "__pycache__", "run.log", ".ruff_cache"}
ARTIFACT_FILES = ("policy.pt", "examples.json")


@dataclass
class Outcome:
    status: str  # ok | crash | timeout | infra
    metrics: dict[str, float] = field(default_factory=dict)
    hidden: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    log: str = ""
    # Learning curve: per seed, a list of {"minute": m, <metric>: value, ...} from the checkpoints train.py saved in
    # $AR_OUT_DIR/checkpoints/ (policy_tMMM.pt), each scored on CURVE_EPISODES visible starts.
    curve: list[list[dict[str, float]]] = field(default_factory=list)
    # Per-seed saved outputs from $AR_OUT_DIR (policy.pt and optional eval examples.json).
    artifacts: dict[int, dict[str, bytes]] = field(default_factory=dict)


def _collect_artifacts(out_dir: Path) -> dict[str, bytes]:
    return {name: path.read_bytes() for name in ARTIFACT_FILES if (path := out_dir / name).is_file()}


CHECKPOINT_RE = re.compile(r"policy_t(\d+)\.pt$")
CURVE_EPISODES = 1024
CURVE_LIMIT_S = 900  # at most this long scoring checkpoints, per seed


def _curve(task_dir: str, eval_cmd: str, env: dict, wrap: list[str], out_dir: Path, log_parts: list[str]):
    """Score each checkpoint train.py saved (newest last) with the eval command on fewer visible starts, never the
    held-out ones. Best effort: a checkpoint that fails to score is skipped."""
    t0 = time.time()
    points: list[dict[str, float]] = []
    checkpoints = sorted(
        (int(m.group(1)), path)
        for path in (out_dir / "checkpoints").glob("policy_t*.pt")
        if (m := CHECKPOINT_RE.search(path.name))
    )
    for minute, path in checkpoints:
        if time.time() - t0 > CURVE_LIMIT_S:
            log_parts.append(f"curve: stopped after {CURVE_LIMIT_S}s, {len(points)} of {len(checkpoints)} scored\n")
            break
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / "policy.pt").symlink_to(path.resolve())
            step_env = {**env, "AR_OUT_DIR": scratch, "AR_EVAL_EPISODES": str(CURVE_EPISODES)}
            try:
                p = subprocess.run(
                    [*wrap, "bash", "-c", eval_cmd],
                    cwd=task_dir,
                    env=step_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=max(60, CURVE_LIMIT_S - (time.time() - t0)),
                    check=False,
                )
            except subprocess.TimeoutExpired:
                log_parts.append(f"curve: checkpoint at {minute} min timed out\n")
                break
        metrics = {k: float(v) for k, v in METRIC_RE.findall(p.stdout)}
        if p.returncode != 0 or not metrics:
            log_parts.append(f"curve: checkpoint at {minute} min failed to score\n")
            continue
        points.append({"minute": float(minute), **metrics})
    return points


def _aggregate(per_seed: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in per_seed[0]:
        vals = [m[k] for m in per_seed if k in m]
        out[k] = statistics.fmean(vals)
        if len(vals) > 1:
            out[f"{k}_std"] = statistics.stdev(vals)
    return out


def execute(
    task_dir: str,
    train_cmd: str,
    eval_cmd: str,
    budget_s: int,
    timeout_s: int,
    seeds: int,
    cache_dir: str,
    holdout_salt: str,
    wrap: list[str],
    first_seed: int = 0,
) -> Outcome:
    """Run train+eval for seeds `first_seed` .. `first_seed + seeds - 1` inside `task_dir`. Pure stdlib so it also
    runs inside Modal."""
    t0 = time.time()
    log_parts: list[str] = []
    visible: list[dict[str, float]] = []
    hidden: list[dict[str, float]] = []
    curves: list[list[dict[str, float]]] = []
    artifacts: dict[int, dict[str, bytes]] = {}
    out_dir = Path(task_dir) / "artifacts"
    base_env = {k: v for k, v in os.environ.items() if k not in ("AR_HOLDOUT_SALT", "AR_HIDDEN_METRICS_FILE")}

    for seed in range(first_seed, first_seed + seeds):
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)  # another seed's
        for name in ARTIFACT_FILES:
            (out_dir / name).unlink(missing_ok=True)
        env = {
            **base_env,
            "AR_SEED": str(seed),
            "AR_TIME_BUDGET": str(budget_s),
            "AR_CACHE_DIR": cache_dir,
            "AR_OUT_DIR": str(out_dir),
            "PYTHONUNBUFFERED": "1",
        }
        with tempfile.NamedTemporaryFile("r", suffix=".json", delete=False) as hf:
            hidden_path = hf.name
        steps = [
            ("train", train_cmd, env, timeout_s),
            ("eval", eval_cmd, {**env, "AR_HOLDOUT_SALT": holdout_salt, "AR_HIDDEN_METRICS_FILE": hidden_path}, 600),
        ]
        stdout = ""
        for name, cmd, step_env, limit in steps:
            log_parts.append(f"===== seed={seed} step={name}: {cmd}\n")
            try:
                p = subprocess.run(
                    [*wrap, "bash", "-c", cmd],
                    cwd=task_dir,
                    env=step_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=limit,
                    check=False,
                )
            except subprocess.TimeoutExpired as e:
                out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
                log_parts.append(out + f"\n!!! {name} exceeded {limit}s, killed\n")
                if seed_files := _collect_artifacts(out_dir):
                    artifacts[seed] = seed_files
                Path(hidden_path).unlink(missing_ok=True)
                return Outcome("timeout", seconds=time.time() - t0, log="".join(log_parts), artifacts=artifacts)
            log_parts.append(p.stdout)
            if p.returncode != 0:
                log_parts.append(f"\n!!! {name} exited {p.returncode}\n")
                if seed_files := _collect_artifacts(out_dir):
                    artifacts[seed] = seed_files
                Path(hidden_path).unlink(missing_ok=True)
                return Outcome("crash", seconds=time.time() - t0, log="".join(log_parts), artifacts=artifacts)
            if name == "eval":
                stdout = p.stdout
        if seed_files := _collect_artifacts(out_dir):
            artifacts[seed] = seed_files
        m = {k: float(v) for k, v in METRIC_RE.findall(stdout)}
        if not m:
            log_parts.append("\n!!! eval printed no METRIC lines\n")
            Path(hidden_path).unlink(missing_ok=True)
            return Outcome("crash", seconds=time.time() - t0, log="".join(log_parts), artifacts=artifacts)
        visible.append(m)
        curves.append(_curve(task_dir, eval_cmd, env, wrap, out_dir, log_parts))
        try:
            hidden.append(json.loads(Path(hidden_path).read_text() or "{}"))
        except json.JSONDecodeError:
            hidden.append({})
        finally:
            Path(hidden_path).unlink(missing_ok=True)

    return Outcome(
        "ok",
        metrics=_aggregate(visible),
        hidden=_aggregate(hidden) if hidden and hidden[0] else {},
        seconds=time.time() - t0,
        log="".join(log_parts),
        curve=curves,
        artifacts=artifacts,
    )


def combine(outcomes: list[Outcome]) -> Outcome:
    """One outcome from per-seed outcomes run separately: the first failure if any seed failed, else metrics averaged
    across seeds (with `_std` entries), as `execute` reports several seeds."""
    log = "".join(o.log for o in outcomes)
    seconds = max(o.seconds for o in outcomes)
    artifacts = {seed: files for o in outcomes for seed, files in o.artifacts.items()}
    for outcome in outcomes:
        if outcome.status != "ok":
            return Outcome(outcome.status, seconds=seconds, log=log, artifacts=artifacts)
    hidden = [o.hidden for o in outcomes if o.hidden]
    return Outcome(
        "ok",
        metrics=_aggregate([o.metrics for o in outcomes]),
        hidden=_aggregate(hidden) if hidden else {},
        seconds=seconds,
        log=log,
        curve=[seed_curve for o in outcomes for seed_curve in o.curve],
        artifacts=artifacts,
    )


def bundle(task_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(task_dir.rglob("*")):
            rel = p.relative_to(task_dir)
            if p.is_file() and not (set(rel.parts) & SKIP):
                tar.add(p, arcname=str(rel))
    return buf.getvalue()
