import io
from types import SimpleNamespace

import numpy as np
import pytest
from elbows_learn.deploy import chunk_node, mapping_view
from elbows_learn.deploy.groot import robotd as groot

SETUP = """[robotd]
joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
[policies.groot.cameras]
front = "scene"
wrist = "wrist"
[policies.groot.mapping]
verified = false
scale = [10, 10, 10, 10, 10, 10]
offset = [0, 90, 90, 0, 0, 5]
"""


class Stop(Exception):
    pass


def test_show_mapping_is_read_only_and_tabulates_model_values(tmp_path, monkeypatch):
    (tmp_path / "setup.toml").write_text(SETUP)
    robot_joints = ["gripper", "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    readings = iter([np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]), np.array([12.0, -0.1, 0.2, 0.3, 0.4, 0.5])])
    calls = []

    class Node:
        def __init__(self, robot, name):
            assert name == "groot-mapping"

        def call(self, service):
            calls.append(service)
            return {"joints": robot_joints, "cameras": []}

        def subscriber(self, topic):
            assert topic == "state"

            def latest():
                q = next(readings, None)
                if q is None:
                    raise Stop
                return SimpleNamespace(q_meas=q, mode="disabled", stamp_ns=chunk_node.clock_ns())

            return SimpleNamespace(latest=latest)

        def publisher(self, topic):
            raise AssertionError("the mapping view must not publish")

    monkeypatch.setattr(mapping_view, "Node", Node)
    monkeypatch.setattr(mapping_view.time, "sleep", lambda seconds: None)
    out = io.StringIO()
    with pytest.raises(Stop):
        mapping_view.show_mapping(tmp_path, "test", groot.GROOT, out=out)
    assert calls == ["describe"]
    last = out.getvalue().split(mapping_view.CLEAR_SCREEN)[-1]
    assert "NOT verified" in last and "mode: disabled" in last
    rows = {
        line.split()[0]: line.split() for line in last.splitlines() if line.split() and line.split()[0] in groot.JOINTS
    }
    # Model joint order, robot in degrees, model = radians * 10 + offset, changes since the first reading.
    assert rows["shoulder_lift"][1:] == ["11.5", "92.0", "+0.0", "+0.0", "92.0", "92.0"]
    assert rows["shoulder_pan"][1:] == ["-5.7", "-1.0", "-11.5", "-2.0", "-1.0", "1.0"]
    # The gripper is shown unclipped, with a note that inference clips it to the model's 0..100.
    assert rows["gripper"][2] == "125.0" and "clipped" in rows["gripper"]
