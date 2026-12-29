import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcap")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "lidar_scan.py"
spec = importlib.util.spec_from_file_location("lidar_scan", SCRIPT)
lidar_scan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lidar_scan)


def test_merges_turns_and_drops_points_without_a_return():
    first = {"stamp_ns": 5_000_000_000, "n": 2, "angle": [0.0, 1.0], "range": [2.0, None], "intensity": [10.0, 0.0]}
    second = {"stamp_ns": 5_100_000_000, "n": 1, "angle": [np.pi / 2], "range": [1.5], "intensity": [20.0]}
    positions, intensity, seconds = lidar_scan.merge([first, second])
    np.testing.assert_allclose(positions, [[2.0, 0.0, 0.0], [0.0, 1.5, 0.0]], atol=1e-9)
    np.testing.assert_allclose(intensity, [10.0, 20.0])
    np.testing.assert_allclose(seconds, [0.0, 0.1])


def test_picks_the_only_lidar_robotd_runs():
    devices = {"front": {"driver": "ldrobot"}, "rear": {"driver": "ldrobot"}, "eye": {"driver": "uvc"}}
    setup = {"robotd": {"devices": ["front", "eye"]}, "devices": devices}
    assert lidar_scan.find_lidar(setup, None) == "front"
    with pytest.raises(SystemExit, match="rear"):
        lidar_scan.find_lidar(setup, "rear")
    setup["robotd"]["devices"].append("rear")
    with pytest.raises(SystemExit, match="--lidar"):
        lidar_scan.find_lidar(setup, None)
    assert lidar_scan.find_lidar(setup, "rear") == "rear"
