"""Run an experiment on a Modal GPU container.

Claude Code cloud sessions have no GPU (4 vCPU / 16 GB), so they act as the "researcher" and ship
each experiment here. The held-out salt comes from the Modal secret `autoresearch-holdout`, which
lives only inside the container: the agent's own environment never sees it.
"""

from __future__ import annotations

from .runner import Outcome, combine
from .task import REPO_ROOT, Profile, Task

CACHE_VOLUME = "autoresearch-cache"
HOLDOUT_SECRET = "autoresearch-holdout"
# Where the task's frozen packages (`Compute.packages`) go in the container; on the PYTHONPATH.
PACKAGES_DIR = "/opt/packages"


def run(
    task: Task,
    profile: Profile,
    payload: bytes,
    *,
    run_id: str | None = None,
    store_on_volume: bool = False,
) -> Outcome:
    import modal

    image = (
        modal.Image.debian_slim(python_version=task.compute.python)
        .pip_install(*task.dependencies())
        .env({"PYTHONPATH": PACKAGES_DIR})
        .add_local_python_source("autoresearch")
    )
    for package in task.compute.packages:
        name = package.rstrip("/").split("/")[-1]
        image = image.add_local_dir(REPO_ROOT / package, f"{PACKAGES_DIR}/{name}", ignore=["**/__pycache__/**"])
    app = modal.App(f"autoresearch-{task.name}")
    secrets = [modal.Secret.from_name(HOLDOUT_SECRET), *(modal.Secret.from_name(s) for s in task.compute.modal_secrets)]
    volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)

    @app.function(
        image=image,
        gpu=task.compute.gpu,
        timeout=profile.timeout_s + 600 + 900 + 300,  # train, eval, learning curve, slack
        volumes={"/cache": volume},
        secrets=secrets,
        serialized=True,
    )
    def remote(
        payload: bytes,
        task_name: str,
        train_cmd: str,
        eval_cmd: str,
        budget_s: int,
        timeout_s: int,
        seed: int,
        run_id: str | None,
        store_on_volume: bool,
    ) -> dict:
        import dataclasses
        import io
        import os
        import tarfile
        from pathlib import Path

        from autoresearch.runner import execute

        os.makedirs("/root/task", exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            tar.extractall("/root/task", filter="data")
        salt = os.environ.pop("AR_HOLDOUT_SALT", "")
        out = execute(
            "/root/task", train_cmd, eval_cmd, budget_s, timeout_s, 1, "/cache", salt, wrap=[], first_seed=seed
        )
        if store_on_volume and run_id and out.artifacts:
            for s, files in out.artifacts.items():
                dest = Path("/cache/artifacts") / task_name / run_id / f"seed_{s}"
                dest.mkdir(parents=True, exist_ok=True)
                for name, data in files.items():
                    (dest / name).write_bytes(data)
        volume.commit()
        return dataclasses.asdict(out)

    # One container per seed, in parallel. Detached, so the runs keep going if this machine sleeps or loses its
    # connection (a laptop lane); the results are collected once the connection comes back.
    with app.run(detach=True):
        calls = [
            remote.spawn(
                payload,
                task.name,
                task.train_cmd,
                task.eval_cmd,
                profile.budget_s,
                profile.timeout_s,
                seed,
                run_id,
                store_on_volume,
            )
            for seed in range(profile.seeds)
        ]
        outcomes = [Outcome(**wait_for(call)) for call in calls]
    return combine(outcomes)


def wait_for(call) -> dict:
    """The function call's result, polling through dropped connections until it finishes."""
    import time

    import modal

    while True:
        try:
            return call.get(timeout=60)
        except modal.exception.FunctionTimeoutError:
            raise  # the run itself exceeded its timeout
        except (TimeoutError, modal.exception.TimeoutError):
            continue  # still running
        except (ConnectionError, OSError, modal.exception.ConnectionError):
            time.sleep(30)
