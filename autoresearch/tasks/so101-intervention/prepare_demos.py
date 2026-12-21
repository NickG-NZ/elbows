"""Create one shared, immutable demonstration dataset and BC actor on Modal.

From the repo root run uv run python autoresearch/tasks/so101-intervention/prepare_demos.py <new-directory>.
"""

import argparse
from pathlib import Path


def launch(name: str) -> None:
    import modal
    from autoresearch.modal_backend import CACHE_VOLUME, PACKAGES_DIR
    from autoresearch.task import REPO_ROOT, Task

    if not name.startswith("paired-") or Path(name).name != name:
        raise ValueError("Use a new directory name starting with paired-")
    task = Task.load("so101-intervention")
    if task.tampered():
        raise RuntimeError("Use the locked simulation and learning packages")
    volume = modal.Volume.from_name(CACHE_VOLUME)
    image = (
        modal.Image.debian_slim(python_version=task.compute.python)
        .pip_install(*task.dependencies())
        .env({"PYTHONPATH": f"/root/task:{PACKAGES_DIR}", "AR_CACHE_DIR": "/cache"})
    )
    for package in task.compute.packages:
        image = image.add_local_dir(
            REPO_ROOT / package, f"{PACKAGES_DIR}/{Path(package).name}", ignore=["**/__pycache__/**"]
        )
    image = image.add_local_dir(task.dir, "/root/task", ignore=["**/__pycache__/**", "run.log"])
    app = modal.App("so101-intervention-demonstrations")

    @app.function(image=image, gpu=task.compute.gpu, volumes={"/cache": volume}, timeout=900, serialized=True)
    def remote(folder: str) -> None:
        from demonstrations import prepare
        from intervention import CACHE

        if (CACHE / folder).exists():
            raise FileExistsError(folder)
        prepare(CACHE / folder)
        volume.commit()

    with modal.enable_output(), app.run(detach=True):
        remote.remote(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    launch(parser.parse_args().name)
