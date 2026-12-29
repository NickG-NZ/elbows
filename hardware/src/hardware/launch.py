"""Start robotd, robotlog and robotview for one local setup."""

import argparse
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[3] / "elbows_rt"


def runtime_binaries() -> dict[str, str]:
    names = ("robotd", "robotlog", "robotview")
    if (RUNTIME / "Cargo.toml").is_file():
        # Cargo reports the actual paths, including for artifacts already up to date.
        build = subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--message-format=json-render-diagnostics",
                *(arg for name in names for arg in ("-p", name)),
            ],
            cwd=RUNTIME,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        artifacts = (json.loads(line) for line in build.stdout.splitlines())
        return {
            artifact["target"]["name"]: artifact["executable"]
            for artifact in artifacts
            if artifact.get("executable") and artifact["target"]["name"] in names
        }

    binaries = {}
    for name in names:
        if not (path := shutil.which(name)):
            raise ValueError(f"Missing runtime binary on PATH: {name}")
        binaries[name] = path
    return binaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", required=True, type=Path, help="rig directory or setup.toml")
    parser.add_argument(
        "--urdf", type=Path, help="viewer model (defaults to robotd.collision.urdf; not needed without joints)"
    )
    args = parser.parse_args()
    setup = args.setup / "setup.toml" if args.setup.is_dir() else args.setup
    try:
        with setup.open("rb") as file:
            daemon = tomllib.load(file)["robotd"]
        robot = daemon["name"]
        model = args.urdf
        if model is None:
            if urdf := daemon.get("collision", {}).get("urdf"):
                model = setup.parent / urdf
            elif daemon["joints"]:
                parser.error("pass --urdf for a setup without robotd.collision.urdf")
        if model is not None and not model.is_file():
            parser.error(f"viewer model does not exist: {model}")
        binaries = runtime_binaries()
        robotd, robotlog, robotview = (binaries[name] for name in ("robotd", "robotlog", "robotview"))
    except subprocess.CalledProcessError as error:
        return error.returncode
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    ready = threading.Event()
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    def relay_daemon(stderr):
        with stderr:
            for line in stderr:
                sys.stderr.write(line)
                if line.startswith(f"robotd: {robot} at ") and " Hz, disabled;" in line:
                    ready.set()

    children = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    try:
        process = subprocess.Popen(
            [robotd, "--setup", args.setup], stderr=subprocess.PIPE, text=True, start_new_session=True
        )
        children.append(process)
        relay = threading.Thread(target=relay_daemon, args=(process.stderr,), daemon=True)
        relay.start()
        while not stopping:
            for child in children:
                if (code := child.poll()) is not None:
                    print(f"{Path(child.args[0]).name} exited with status {code}", file=sys.stderr)
                    return code if code >= 0 else 128 - code
            if len(children) == 1 and ready.is_set():
                view = [robotview, "--robot", robot, *(["--urdf", model] if model else [])]
                for command in ([robotlog, "--setup", args.setup], view):
                    children.append(subprocess.Popen(command, start_new_session=True))
            time.sleep(0.1)
        return 0
    except OSError as error:
        print(f"robot-launch: {error}", file=sys.stderr)
        return 1
    finally:
        for child in children:
            child.terminate()
        for child in children:
            child.wait()
        if children:
            relay.join()


if __name__ == "__main__":
    sys.exit(main())
