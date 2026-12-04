"""Plan latency from recorded state, plan and policy_prediction messages."""

import json

import pytest
from elbows_learn.deploy.latency import PUBLISHED, PlanLatency, plan_latencies, read_recording, summary


def recording() -> list[tuple[str, dict]]:
    def prediction(plan_seq: int, received_ns: int, outcome: int = PUBLISHED) -> dict:
        return {"outcome": outcome, "received_ns": received_ns, "plan": {"seq": plan_seq, "n": 2}}

    return [
        ("state", {"stamp_ns": 1_000_000, "plan_seq": 0}),
        ("policy_prediction", prediction(7, 3_000_000)),
        ("plan", {"seq": 7, "obs_stamp_ns": 1_000_000}),
        ("state", {"stamp_ns": 5_000_000, "plan_seq": 0}),
        ("state", {"stamp_ns": 9_000_000, "plan_seq": 7}),
        ("state", {"stamp_ns": 13_000_000, "plan_seq": 7}),
        # A dry-run prediction isn't a published plan's output.
        ("policy_prediction", prediction(8, 14_000_000, outcome=3)),
        ("plan", {"seq": 8, "obs_stamp_ns": 13_000_000}),
        ("state", {"stamp_ns": 17_000_000, "plan_seq": 8}),
        ("plan", {"seq": 9, "obs_stamp_ns": 17_000_000}),
    ]


def test_plans_are_timed_from_measurement_to_first_state_following_them():
    assert plan_latencies(recording()) == [
        PlanLatency(7, measured_ns=1_000_000, output_ns=3_000_000, applied_ns=9_000_000),
        PlanLatency(8, measured_ns=13_000_000, output_ns=None, applied_ns=17_000_000),
        PlanLatency(9, measured_ns=17_000_000, output_ns=None, applied_ns=None),
    ]
    text = summary(plan_latencies(recording()))
    assert "measured -> output" in text and "2 plans applied, 1 never; 1 with a policy_prediction" in text


def test_summary_without_applied_plans():
    assert "none of 1 plans" in summary([PlanLatency(1, measured_ns=0)])


def write_recording(path, messages, finish=True):
    """An MCAP file in robotlog's layout: one JSON channel per topic, zstd chunks."""
    mcap_writer = pytest.importorskip("mcap.writer")
    with path.open("wb") as file:
        writer = mcap_writer.Writer(file, chunk_size=256)
        writer.start()
        schema = writer.register_schema("any", "jsonschema", b"{}")
        channels = {}
        for time_ns, (topic, value) in enumerate(messages):
            if topic not in channels:
                channels[topic] = writer.register_channel(topic, "json", schema)
            writer.add_message(channels[topic], log_time=time_ns, data=json.dumps(value).encode(), publish_time=time_ns)
        if finish:
            writer.finish()


def test_reads_robotlog_json_channels(tmp_path):
    path = tmp_path / "run.mcap"
    write_recording(path, recording() + [("diagnostics/node/1", {"message": "ignored"})])
    assert plan_latencies(read_recording(path)) == plan_latencies(recording())


def test_reads_a_recording_still_being_written(tmp_path):
    """No summary or footer yet, and the file may end anywhere inside the chunk being written."""
    path = tmp_path / "live.mcap"
    write_recording(path, recording() * 20, finish=False)
    data = path.read_bytes()
    plans_read = []
    for cut in range(8, len(data), 7):
        path.write_bytes(data[:cut])
        plans_read.append(len(plan_latencies(read_recording(path))))
    assert plans_read == sorted(plans_read) and plans_read[-1] == 3
