"""Per-plan latency of any policy node, from a robotlog recording (docs/logging.md).

    uv run elbows-learn latency recordings/so101-....mcap

Each plan published on `plan` is timed from the robot measurement it was computed from (`obs_stamp_ns`) to
robotd applying it: the stamp of the first recorded `state` that follows it (`plan_seq`). When the node also
publishes `policy_prediction`, that time is split at the prediction's `received_ns` (the policy's output
ready). robotd and policy nodes on the robot's host share CLOCK_MONOTONIC, so the stages are exact there;
robotlog records every state in order, so "applied" is the first cycle that used the plan. A recording still
being written can be read too: the report covers what robotlog has flushed so far.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# PolicyPrediction.outcome for a plan the node published (see docs/logging.md).
PUBLISHED = 4


@dataclass
class PlanLatency:
    """One plan's timeline, in the robot's CLOCK_MONOTONIC ns."""

    seq: int
    measured_ns: int
    # The policy's output ready (policy_prediction.received_ns); None without a prediction.
    output_ns: int | None = None
    # robotd's first state following the plan; None if it never did.
    applied_ns: int | None = None


def read_recording(path: Path) -> Iterator[tuple[str, dict]]:
    """The recording's state, plan and policy_prediction messages as (topic, value), in file order.

    Works while robotlog is still writing: it reads from the start rather than seeking the summary robotlog only
    writes on exit, and stops at a last chunk still being written. robotlog flushes complete chunks every
    `flush_interval_ms` (1 s by default), so a live read lags by about that.
    """
    # Optional dependencies: the `robot` extra.
    from mcap.exceptions import EndOfFile
    from mcap.reader import NonSeekingReader

    with path.open("rb") as file:
        messages = NonSeekingReader(file).iter_messages(
            topics=["state", "plan", "policy_prediction"], log_time_order=False
        )
        try:
            for _schema, channel, message in messages:
                yield channel.topic, json.loads(message.data)
        except (EndOfFile, struct.error):  # the end of what robotlog has written so far
            return


def plan_latencies(messages: Iterable[tuple[str, dict]]) -> list[PlanLatency]:
    """Every published plan's timeline, in plan order."""
    plans: dict[int, PlanLatency] = {}
    output_ns: dict[int, int] = {}
    first_followed_ns: dict[int, int] = {}
    for topic, value in messages:
        if topic == "plan":
            plans.setdefault(value["seq"], PlanLatency(value["seq"], value["obs_stamp_ns"]))
        elif topic == "policy_prediction":
            if value["outcome"] == PUBLISHED and value["plan"]["n"] > 0:
                output_ns[value["plan"]["seq"]] = value["received_ns"]
        elif topic == "state":
            seq, stamp_ns = value["plan_seq"], value["stamp_ns"]
            first_followed_ns[seq] = min(stamp_ns, first_followed_ns.get(seq, stamp_ns))
    for seq, plan in plans.items():
        plan.output_ns = output_ns.get(seq)
        plan.applied_ns = first_followed_ns.get(seq)
    return [plans[seq] for seq in sorted(plans)]


def summary(latencies: list[PlanLatency]) -> str:
    """Median / 95th percentile / max of each stage, in ms."""
    applied = [plan for plan in latencies if plan.applied_ns is not None]
    if not applied:
        return f"latency: none of {len(latencies)} plans was seen applied"
    split = [plan for plan in applied if plan.output_ns is not None]

    def stats(label: str, values_ns: list[int]) -> str:
        ms = np.array(values_ns) / 1e6
        return f"{label:<22}{np.median(ms):7.1f} {np.percentile(ms, 95):7.1f} {ms.max():7.1f}"

    lines = [f"{'latency ms':<22}{'median':>7} {'95th':>7} {'max':>7}"]
    if split:
        lines.append(stats("measured -> output", [plan.output_ns - plan.measured_ns for plan in split]))
        lines.append(stats("output -> applied", [plan.applied_ns - plan.output_ns for plan in split]))
    lines.append(stats("measured -> applied", [plan.applied_ns - plan.measured_ns for plan in applied]))
    never = len(latencies) - len(applied)
    lines.append(f"{len(applied)} plans applied, {never} never; {len(split)} with a policy_prediction")
    return "\n".join(lines)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("latency", help="per-plan latency from a robotlog recording")
    parser.add_argument("recording", type=Path, help="a robotlog .mcap file")
    parser.set_defaults(fn=cmd_latency)


def cmd_latency(args: argparse.Namespace) -> None:
    print(summary(plan_latencies(read_recording(args.recording))))
