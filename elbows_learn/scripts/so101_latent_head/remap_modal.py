"""Remap the archived production demonstrations on CPU workers on their existing Modal volume."""

import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path
from shutil import copyfile

import modal
from elbows_learn.deploy.flux.server import ROOT
from varied_cloud import HERE, SCRIPTS, image, volume

app = modal.App("elbows-so101-dual-camera-remap")
runtime = image.add_local_python_source("varied_cloud").add_local_file(
    HERE / "remap_pickup.py", f"{SCRIPTS}/remap_pickup.py"
)
DATASET = "so101-varied-placements-cloud-v1"


@app.function(image=runtime, volumes={"/data": volume}, cpu=2, memory=4096, max_containers=24, timeout=2400, retries=1)
def convert(dataset, cases):
    volume.reload()
    dest = Path("/data") / dataset
    (dest / "records").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        jobs = Path(tmp) / "cases.json"
        jobs.write_text(json.dumps(cases))
        subprocess.run(
            [
                f"{ROOT}/.venv/bin/python",
                f"{SCRIPTS}/remap_pickup.py",
                str(dest),
                "--runs",
                "/data",
                "--cases",
                str(jobs),
            ],
            cwd=SCRIPTS,
            check=True,
        )
    volume.commit()
    batch = []
    for c in cases:
        r = json.loads((dest / "records" / f"{c['seed']}.json").read_text())
        data = (dest / r["split"] / r["file"]).read_bytes() if r["status"] == "placed" else None
        batch.append((r, data))
    return batch


STOCK_REVISION = "b4b8a7c"
extras_image = runtime
for module in ("dagger_collect", "varied_eval", "remap_recovery", "reconstruct_stock"):
    extras_image = extras_image.add_local_file(HERE / (module + ".py"), f"{SCRIPTS}/{module}.py")


@app.function(
    image=extras_image, volumes={"/data": volume}, cpu=2, memory=4096, max_containers=24, timeout=2400, retries=1
)
def convert_extras(dataset, cases, stock_code, weights, retry_recoveries):
    volume.reload()
    dest = Path("/data") / dataset
    python = f"{ROOT}/.venv/bin/python"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        checkpoint = work / "base.pt"
        checkpoint.write_bytes(weights)
        stock = work / "stock" / "elbows_learn/scripts/so101_latent_head"
        stock.mkdir(parents=True)
        setup = stock.parents[2] / "hardware/setups/so101/setup.toml"
        setup.parent.mkdir(parents=True)
        copyfile(Path(SCRIPTS).parents[2] / "hardware/setups/so101/setup.toml", setup)
        for name, content in stock_code.items():
            (stock / name).write_bytes(content)
        copyfile(Path(SCRIPTS) / "reconstruct_stock.py", stock / "reconstruct_stock.py")
        batch = []
        for case, inputs in cases:
            rows = cached_records(dest, case)
            retry = retry_recoveries and rows and needs_recovery_retry(rows[-1])
            if not rows or retry:
                folder = work / str(case["seed"])
                folder.mkdir()
                (folder / "case.json").write_text(json.dumps(case))
                for name, content in inputs.items():
                    (folder / name).write_bytes(content)
                if case["source"] == "so101-varied-placements-v1":
                    (folder / "source.npz").rename(folder / "ordinary.npz")
                else:
                    subprocess.run(
                        [python, str(stock / "reconstruct_stock.py"), str(folder), str(checkpoint)],
                        cwd=stock,
                        check=True,
                    )
                cmd = [python, f"{SCRIPTS}/remap_recovery.py", str(work), str(dest), str(folder), str(checkpoint)]
                subprocess.run(
                    [*cmd, "--retry-recovery"] if retry else cmd,
                    cwd=SCRIPTS,
                    check=True,
                )
                volume.commit()
                rows = cached_records(dest, case)
                if not rows:
                    raise RuntimeError(f"Missing remap result for {case['seed']}")
            for r in rows:
                if retry_recoveries and r.get("kind") != "recovery":
                    continue
                data = (dest / r["split"] / r["file"]).read_bytes() if r["status"] == "placed" else None
                batch.append((r, data))
        return batch


def record_folders(case):
    if case.get("kind") == "alternate":
        return ("alternate-records",)
    if case["source"] == "so101-dagger-v1":
        return ("records", "recovery-records")
    return ("records",)


def needs_recovery_retry(record):
    return (
        record.get("kind") == "recovery"
        and record["status"] != "placed"
        and record["original_replay"]["status"] == "failed_placement"
        and "archived_handoff_retry" not in record
    )


def cached_records(dest, case):
    rows = []
    for name in record_folders(case):
        path = dest / name / f"{case['seed']}.json"
        if not path.is_file():
            return []
        r = json.loads(path.read_text())
        if any(r.get(k) != v for k, v in case.items()):
            raise ValueError(f"Cached scene differs from its source: {path}")
        if r["status"] == "placed" and not (dest / r["split"] / r["file"]).is_file():
            return []
        rows.append(r)
    return rows


def archived_arrays(path, names):
    import numpy as np

    buf = io.BytesIO()
    with np.load(path) as data:
        np.savez_compressed(buf, **{k: data[k] for k in names})
    return buf.getvalue()


@app.function(image=runtime, volumes={"/data": volume}, cpu=2, memory=2048, timeout=1800)
def publish(dataset, files):
    volume.reload()
    root = Path("/data") / dataset
    for name in ("manifest.json", "recovery-manifest.json", "alternate-manifest.json"):
        for r in json.loads(files[name]):
            if r["status"] == "placed":
                archive = root / r["split"] / r["file"]
                if hashlib.sha256(archive.read_bytes()).hexdigest() != r["sha256"]:
                    raise ValueError(f"Archive digest mismatch: {archive}")
    for name, data in files.items():
        tmp = root / (name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(root / name)
    volume.commit()


@app.local_entrypoint()
def main(
    output: str,
    dataset: str = "so101-soft-fin-dual-v1",
    extras: bool = False,
    finalize: bool = False,
    early_lifts: bool = False,
    retry_recoveries: bool = False,
):
    from remap_pickup import early_lift_cases, source_cases

    dest = Path(output)
    if finalize:
        from audit_remap import finalize as audit

        print(json.dumps(audit(dest), indent=2), flush=True)
        publish.remote(
            dataset,
            {
                n: (dest / n).read_bytes()
                for n in ("manifest.json", "recovery-manifest.json", "alternate-manifest.json", "summary.json")
            },
        )
        return
    (dest / "records").mkdir(parents=True, exist_ok=True)
    runs = Path("runs")
    (dest / "recovery-records").mkdir(exist_ok=True)
    cases = [r for r in source_cases(runs) if (r["source"] != DATASET) == (extras or retry_recoveries)]

    if early_lifts:
        cases = list(early_lift_cases(runs))
        (dest / "alternate-records").mkdir(exist_ok=True)

    if retry_recoveries:
        cases = [
            r
            for r in cases
            if r["source"] == "so101-dagger-v1" and (rows := cached_records(dest, r)) and needs_recovery_retry(rows[-1])
        ]
    else:
        cases = [r for r in cases if not cached_records(dest, r)]
    if extras or early_lifts or retry_recoveries:
        code = {}
        for module in (
            "rollout",
            "scripted_expert",
            "varied_pickup",
            "varied_bc",
            "varied_eval",
            "placement",
            "dagger_collect",
        ):
            if early_lifts and module not in ("scripted_expert", "rollout"):
                continue
            revision = "6163380" if early_lifts else STOCK_REVISION
            name = module + ".py"
            code[name] = subprocess.check_output(
                ["git", "show", f"{revision}:elbows_learn/scripts/so101_latent_head/{name}"]
            )
        weights = (runs / "so101-varied-bc-v1/policy.pt").read_bytes()
        payload = []
        for c in cases:
            root = runs / c["source"]
            if c["source"] == "so101-dagger-v1":
                inputs = {}
                for role in ("ordinary", "correction"):
                    [path] = (root / "pairs").glob(f"*/{c['seed']}-{role}.npz")
                    inputs["source-" + role + ".npz"] = archived_arrays(path, ("ticks", "robot", "delta"))
            else:
                path = root / c["source_file"] if "episode" in c else root / c["split"] / c["source_file"]
                inputs = {"source.npz": archived_arrays(path, ("command", "phase"))}
            payload.append((c, inputs))
        chunks = [payload[i : i + 3] for i in range(0, len(payload), 3)]
        jobs = convert_extras.starmap(
            [(dataset, chunk, code, weights, retry_recoveries) for chunk in chunks], order_outputs=False
        )
    else:
        chunks = [cases[i : i + 5] for i in range(0, len(cases), 5)]
        jobs = convert.starmap([(dataset, chunk) for chunk in chunks], order_outputs=False)
    print(f"{len(cases)} source scenes, {len(chunks)} CPU jobs", flush=True)
    done = 0
    for batch in jobs:
        for r, data in batch:
            if data is not None:
                folder = dest / r["split"]
                folder.mkdir(parents=True, exist_ok=True)
                archive = folder / r["file"]
                tmp = archive.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(archive)
            record_folder = "recovery-records" if r.get("kind") == "recovery" else "records"
            if r.get("kind") == "alternate":
                record_folder = "alternate-records"
            (dest / record_folder / f"{r['seed']}.json").write_text(json.dumps(r, allow_nan=False) + "\n")
            if r.get("kind") != "recovery" or retry_recoveries:
                done += 1
        print(done, "/", len(cases), flush=True)
