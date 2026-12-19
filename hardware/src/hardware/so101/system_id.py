"""Identify the SO-101 servos' response: position steps on each joint at several operating angles and magnitudes,
then a fit of the response stage the simulator uses (natural frequency, damping ratio, delay) to each step.

    uv run so101-system-id --setup hardware/setups/so101                # plan the steps and check them (no motion)
    uv run so101-system-id --setup hardware/setups/so101 --sim          # run them in simulation and fit
    uv run so101-system-id --setup hardware/setups/so101 --execute      # run them on the arm and fit
    uv run so101-system-id --fit hardware/outputs/system_id/<run>.npz   # fit a saved run again

The simulator's servo model (`actuators_robotd.toml`) passes robotd's commanded position (already slew-limited to
robotd's speed limit) through a second-order response, fitted once to a 10 s policy run at the old servo settings.
This measures it directly. If the servos behave linearly, the fit should not depend on the step's size or the
joint's angle; differences show load (gravity on the shoulder and elbow), friction or saturation. Overshoot, rise
time and final error are read off the data; the fitted delay trades off against the frequency at 100 Hz telemetry,
so read it with them. In simulation (--sim) the fit recovers the model to within ~5% on the wrist.

Each test moves the arm slowly to a start pose (the base pose with one joint at an operating angle), lets it
settle, steps that joint by the magnitude, records the response, then steps back and records again. Before
anything moves, every pose along every move is checked against the rig's joint limits (less a margin) and its
collision shapes (`[robotd.collision]`: links against each other and the desk), with the step extended by the
overshoot an underdamped servo could add. Tests that fail the check are skipped and listed.

On the arm, robotd also enforces its own limits: its speed limit, the 0.3 rad plan jump limit (each step plan
starts at the current command), its collision guard, and its tracking-error fault. Each step plan carries the
current model's predicted response as its state reference, so a servo that follows roughly as modelled never
trips the tracking fault; one far off (more than 10 deg for 0.3 s) latches Fault and holds, as intended. Keep
steps at 20 deg or less for that reason. Ctrl-C holds the arm where it is.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

STEP_DT_S = 0.025  # plan waypoint spacing for steps; 63 intervals cover 1.575 s
SETTLE_S = 1.0  # hold at the start pose before stepping
TRANSFER_SPEED = 0.8  # rad/s, moves between start poses
OVERSHOOT_ALLOWANCE = 0.5  # fraction of the step the check adds beyond the target (and before the start)
DEFAULT_MAGNITUDES_DEG = (5.0, 10.0, 20.0)
DEFAULT_OPERATING_FRACTIONS = (0.0, 0.5, 1.0)  # of each joint's clear range, less the largest step at each end
# Arm raised and folded forward, gripper half open, clear of the desk: the pose the other joints keep.
DEFAULT_BASE_POSE = (0.0, -0.55, 0.26, 1.4, 0.0, 0.6)


@dataclass(frozen=True)
class StepTest:
    joint: str
    index: int
    operating: float  # rad, the joint's angle at the start pose
    magnitude: float  # rad, signed
    start: tuple[float, ...]  # rad, every joint

    @property
    def target(self) -> np.ndarray:
        target = np.array(self.start)
        target[self.index] += self.magnitude
        return target


# --- safety checks --------------------------------------------------------------------------------------------


class CollisionCheck:
    """Clearance of a pose under the rig's collision shapes: links against each other (not parent-child pairs)
    and against the desk, in metres. Uses the same URDF and shapes as robotd's guard."""

    def __init__(self, setup_dir: Path, collision: dict, joints: list[str]):
        import mujoco
        from elbows_sim.formats.collision_shapes import load_collision_shapes

        urdf = (setup_dir / collision["urdf"]).resolve()
        self.shapes = load_collision_shapes((setup_dir / collision["shapes"]).resolve())
        spec = mujoco.MjSpec.from_file(str(urdf))
        spec.compiler.fusestatic = False  # keep the base link a body of its own (MuJoCo merges it into the world)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.qpos = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joints
        ]
        self.bodies = {link: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, link) for link in self.shapes}
        missing = [link for link, body in self.bodies.items() if body < 0]
        if missing:
            raise ValueError(f"links with collision shapes but no body in {urdf.name}: {', '.join(missing)}")
        adjacent = set()
        for joint in ET.parse(urdf).getroot().findall("joint"):
            adjacent.add(frozenset((joint.find("parent").get("link"), joint.find("child").get("link"))))
        self.pairs = [(a, b) for a, b in itertools.combinations(self.shapes, 2) if frozenset((a, b)) not in adjacent]
        base = next(iter(self.shapes))  # the URDF's root link sits on the desk
        self.desk_links = [link for link in self.shapes if link != base]
        self.ground = float(collision.get("ground_z_m", 0.0))
        self._mujoco = mujoco

    def distances(self, q: np.ndarray) -> dict[str, float]:
        """Distance (m, negative: overlapping) of every checked pair, and of every link but the base from the desk."""
        from elbows_sim.core.collision import closest_link_pairs, place_shapes, plane_distance

        for address, value in zip(self.qpos, q, strict=True):
            self.data.qpos[address] = value
        self._mujoco.mj_kinematics(self.model, self.data)
        poses = {
            link: (self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy())
            for link, body in self.bodies.items()
        }
        placed = place_shapes(self.shapes, poses)
        distances = {f"{c.first} / {c.second}": c.distance for c in closest_link_pairs(placed, self.pairs)}
        for shape in placed:
            if shape.link in self.desk_links:
                key = f"{shape.link} / desk"
                distances[key] = min(distances.get(key, math.inf), plane_distance(shape, self.ground))
        return distances


class Clearance:
    """robotd's rule with a larger margin: every pair keeps `margin` apart, except pairs already closer in the
    reference pose (the shoulder always sits ~10 mm above the desk), which may come no closer than they are there
    less `tolerance`."""

    def __init__(self, check: CollisionCheck, reference: np.ndarray, margin: float, tolerance: float = 0.002):
        self.check = check
        self.required = {
            pair: min(margin, distance - tolerance) for pair, distance in check.distances(reference).items()
        }

    def problem(self, q: np.ndarray) -> str | None:
        for pair, distance in self.check.distances(q).items():
            if distance < self.required[pair]:
                return f"{pair} {distance * 1000:.0f} mm apart (needs {self.required[pair] * 1000:.0f})"
        return None


def path_problem(
    clearance: Clearance, start: np.ndarray, end: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> str | None:
    """Why the straight joint-space path from `start` to `end` is unsafe, or None."""
    if np.any(end < lower) or np.any(end > upper) or np.any(start < lower) or np.any(start > upper):
        return "outside the joint limits less the margin"
    count = max(2, math.ceil(np.max(np.abs(end - start)) / math.radians(2)) + 1)
    for s in np.linspace(0.0, 1.0, count):
        problem = clearance.problem(start + s * (end - start))
        if problem:
            return problem
    return None


def clear_range(clearance: Clearance, base: np.ndarray, index: int, lower: float, upper: float) -> tuple[float, float]:
    """The interval around the base pose's angle that joint `index` can move through, alone, while staying clear."""
    step = math.radians(1)

    def edge(direction: float) -> float:
        angle = base[index]
        while lower <= angle + direction * step <= upper:
            pose = base.copy()
            pose[index] = angle + direction * step
            if clearance.problem(pose):
                break
            angle += direction * step
        return angle

    return edge(-1.0), edge(1.0)


def design_tests(
    joints: list[str],
    test_joints: list[str],
    base: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    fractions: tuple[float, ...],
    magnitudes: tuple[float, ...],
    clearance: Clearance,
) -> tuple[list[StepTest], list[str]]:
    """Steps out and back at each operating angle, magnitude and direction that pass the safety check. Operating
    angles are fractions of the range each joint can sweep from the base pose (the others held) while staying clear,
    less the largest step and its overshoot at each end."""
    tests, skipped = [], []
    reach = max(magnitudes) * (1 + OVERSHOOT_ALLOWANCE)
    for joint in test_joints:
        index = joints.index(joint)
        low, high = clear_range(clearance, base, index, lower[index], upper[index])
        low, high = low + reach, high - reach
        if low >= high:
            skipped.append(f"{joint}: no room for the largest step from the base pose")
            continue
        print(f"{joint}: operating angles within {math.degrees(low):+.0f} to {math.degrees(high):+.0f} deg")
        for fraction, magnitude, sign in itertools.product(fractions, magnitudes, (1.0, -1.0)):
            start = base.copy()
            start[index] = low + fraction * (high - low)
            step = sign * magnitude
            test = StepTest(joint, index, float(start[index]), step, tuple(map(float, start)))
            # The step's swept range, with overshoot past the target and back past the start.
            before = start.copy()
            before[index] -= OVERSHOOT_ALLOWANCE * step
            after = test.target
            after[index] += OVERSHOOT_ALLOWANCE * step
            problem = path_problem(clearance, base, start, lower, upper) or path_problem(
                clearance, before, after, lower, upper
            )
            label = f"{joint} at {math.degrees(start[index]):+.0f} deg, step {math.degrees(step):+.0f} deg"
            if problem:
                skipped.append(f"{label}: {problem}")
            else:
                tests.append(test)
    return tests, skipped


# --- the servo model -------------------------------------------------------------------------------------------


def slew(command: np.ndarray, dt: float, max_speed: float, initial: float) -> np.ndarray:
    """robotd's speed limit applied to a commanded trajectory."""
    out = np.empty_like(command)
    position = initial
    for i, goal in enumerate(command):
        position += float(np.clip(goal - position, -max_speed * dt, max_speed * dt))
        out[i] = position
    return out


def second_order_response(
    time_s: np.ndarray, command: np.ndarray, omega: float, zeta: float, delay: float, initial: float
) -> np.ndarray:
    """The response x'' = omega^2 (u(t - delay) - x) - 2 zeta omega x' to a sampled command, from rest at `initial`,
    integrated at 1 ms with the command linearly interpolated."""
    fine = np.arange(time_s[0], time_s[-1] + 1e-9, 0.001)
    command_fine = np.interp(fine - delay, time_s, command, left=command[0])
    x, v = initial, 0.0
    out = np.empty_like(fine)
    for i, u in enumerate(command_fine):
        out[i] = x
        a = omega**2 * (u - x) - 2 * zeta * omega * v
        v += a * 0.001
        x += v * 0.001
    return np.interp(time_s, fine, out)


def model_parameters(joints: list[str]) -> dict[str, tuple[float, float]]:
    from elbows_sim.formats.actuators import load_actuators
    from elbows_sim.robots.so101 import HERE

    servos = load_actuators(HERE / "actuators_robotd.toml", joints)
    return {j: (servos[j].response_frequency, servos[j].response_damping) for j in joints}


@dataclass
class Fit:
    omega: float  # rad/s
    zeta: float
    delay: float  # s
    rmse_deg: float
    overshoot: float  # fraction of the step
    rise_s: float  # 10-90 %
    final_error_deg: float  # measured minus target, at the end


def fit_step(time_s: np.ndarray, command: np.ndarray, measured: np.ndarray) -> Fit:
    """Least-squares fit of the second-order response from the commanded to the measured angle: a coarse grid,
    then three rounds of refinement around the best point."""
    initial = float(measured[0])

    def error(omega: float, zeta: float, delay: float) -> float:
        predicted = second_order_response(time_s, command, omega, zeta, delay, initial)
        return float(np.sqrt(np.mean((predicted - measured) ** 2)))

    best = min(
        (
            (error(w, z, d), w, z, d)
            for w in np.geomspace(2, 40, 12)
            for z in (0.2, 0.4, 0.7, 1.0)
            for d in (0.0, 0.01, 0.02, 0.035, 0.05, 0.07)
        ),
        key=lambda candidate: candidate[0],
    )
    span = (0.35, 0.2, 0.015)
    for _ in range(3):
        _, w0, z0, d0 = best
        grid = itertools.product(
            w0 * np.exp(np.linspace(-span[0], span[0], 7)),
            np.clip(z0 + np.linspace(-span[1], span[1], 7), 0.02, 3.0),
            np.clip(d0 + np.linspace(-span[2], span[2], 5), 0.0, 0.15),
        )
        best = min([best, *((error(w, z, d), w, z, d) for w, z, d in grid)], key=lambda candidate: candidate[0])
        span = tuple(s / 2.5 for s in span)
    rmse, omega, zeta, delay = best
    step = float(command[-1] - command[0])
    target = command[-1]
    if step > 0:
        overshoot = max(0.0, float(np.max(measured) - target)) / step
    else:
        overshoot = max(0.0, float(target - np.min(measured))) / -step
    progress = (measured - measured[0]) / step
    rise_start = time_s[np.argmax(progress >= 0.1)] if np.any(progress >= 0.1) else math.nan
    rise_end = time_s[np.argmax(progress >= 0.9)] if np.any(progress >= 0.9) else math.nan
    return Fit(
        omega,
        zeta,
        delay,
        math.degrees(rmse),
        overshoot,
        float(rise_end - rise_start),
        math.degrees(measured[-1] - target),
    )


# --- running ---------------------------------------------------------------------------------------------------


@dataclass
class Record:
    """One step's telemetry: time (s, from the step plan's start), robotd's slew-limited command and the measured
    angle of the stepped joint."""

    test: StepTest
    direction: str  # "out" or "back"
    time_s: np.ndarray
    command: np.ndarray
    measured: np.ndarray


def step_waypoints(start: np.ndarray, target: np.ndarray) -> np.ndarray:
    """A step plan: the start pose, then the target from the next waypoint on (robotd slews between them)."""
    from elbows_rt import MAX_WAYPOINTS

    waypoints = np.repeat(target[None], MAX_WAYPOINTS, axis=0)
    waypoints[0] = start
    return waypoints.astype(np.float32)


def predicted_reference(
    waypoints: np.ndarray,
    start: np.ndarray,
    max_speed: float,
    params: dict[str, tuple[float, float]],
    joints: list[str],
) -> np.ndarray:
    """The model's expected measured angles at each waypoint, for robotd's tracking check."""
    time_s = np.arange(len(waypoints)) * STEP_DT_S
    fine_time = np.arange(0.0, time_s[-1] + 1e-9, 0.005)
    reference = np.empty_like(waypoints)
    for j, joint in enumerate(joints):
        goal = np.interp(fine_time, time_s, waypoints[:, j])
        command = slew(goal, 0.005, max_speed, float(start[j]))
        omega, zeta = params[joint]
        response = second_order_response(fine_time, command, omega, zeta, 0.0, float(start[j]))
        reference[:, j] = np.interp(time_s, fine_time, response)
    return reference.astype(np.float32)


def run_in_sim(tests: list[StepTest], joints: list[str], base: np.ndarray, max_speed: float) -> list[Record]:
    """The tests in MuJoCo with the rig's actuator model, logged as robotd would log them (100 Hz)."""
    import torch
    from elbows_sim.backends.mujoco_cpu import MujocoSim
    from elbows_sim.core.spec import SceneSpec
    from elbows_sim.robots import so101_robot
    from elbows_sim.scenes import ARM_TABLETOP

    robot = so101_robot(actuators="actuators_robotd.toml")
    scene = SceneSpec("system_id", {"mjcf": ARM_TABLETOP}, tuple(joints), robot=robot, decimation=2)
    sim = MujocoSim(scene, num_envs=1)
    env = torch.tensor([0])
    dt = sim.control_dt
    records = []

    def hold(target: np.ndarray, seconds: float) -> None:
        for _ in range(round(seconds / dt)):
            sim.set_action(sim.action_of(torch.tensor(target, dtype=torch.float32)[None]))
            sim.step()

    try:
        q = torch.tensor(base, dtype=torch.float32)[None]
        sim.set_joint_state(env, q, torch.zeros_like(q))
        for test in tests:
            start, target = np.array(test.start), test.target
            hold(start, SETTLE_S + float(np.max(np.abs(start - sim.joint_pos()[0].numpy()))) / TRANSFER_SPEED)
            for direction, origin, goal in (("out", start, target), ("back", target, start)):
                steps = round((63 * STEP_DT_S) / dt)
                command = slew(np.full(steps, goal[test.index]), dt, max_speed, float(origin[test.index]))
                measured = np.empty(steps)
                for k in range(steps):
                    sim.set_action(sim.action_of(torch.tensor(goal, dtype=torch.float32)[None]))
                    sim.step()
                    measured[k] = float(sim.joint_pos()[0, test.index])
                time_s = (np.arange(steps) + 1) * dt
                records.append(Record(test, direction, time_s, command, measured))
    finally:
        sim.close()
    return records


def run_on_robot(
    tests: list[StepTest], joints: list[str], rig: dict, setup_dir: Path, params: dict[str, tuple[float, float]]
) -> list[Record]:
    """The tests on the arm through robotd, recorded by robotlog as well."""
    from elbows_rt import Node, Plan

    from .joint_speed import fresh_state, ramped_waypoints, record_move

    max_speed = rig["safety"]["max_speed_rad_s"]
    node = Node(rig["name"], "system_id")
    states = node.subscriber("state")
    publisher = node.publisher("plan")
    state = fresh_state(states, len(joints))
    if state.mode != "hold":
        raise SystemExit(f"Robot is {state.mode}. Enable it (robotctl enable) and wait for Hold before running.")
    input(f"{len(tests)} tests, each a slow move, a step out and a step back. Clear the arm and press Enter: ")
    records: list[Record] = []

    def run_plan(waypoints: np.ndarray, dt_ns: int, reference: np.ndarray | None, joint: int | None):
        """Publish a plan from the current hold and follow it to its end (plus SETTLE_S); its telemetry."""
        nonlocal state
        state = fresh_state(states, len(joints))
        if state.mode != "hold":
            raise SystemExit(f"Robot is {state.mode}, expected Hold.")
        seq = state.plan_seq + 1
        rejected = state.plans_rejected
        publisher.publish(Plan(seq, state.stamp_ns, state.stamp_ns, dt_ns, waypoints, state_targets=reference))
        t0, end_ns = state.stamp_ns, state.stamp_ns + (len(waypoints) - 1) * dt_ns + int(SETTLE_S * 1e9)
        stamps, commands, measured = [], [], []
        deadline = time.monotonic() + (end_ns - t0) * 1e-9 + 3
        while state.stamp_ns < end_ns:
            state = states.wait(0.25)
            if state is None or time.monotonic() > deadline:
                raise SystemExit("Timed out waiting for robotd telemetry.")
            if state.plans_rejected != rejected or state.mode not in ("running", "hold"):
                raise SystemExit(f"robotd refused or stopped the plan (mode {state.mode}). Check robotd's log.")
            if joint is not None:
                stamps.append((state.stamp_ns - t0) * 1e-9)
                commands.append(float(state.q_cmd[joint]))
                measured.append(float(state.q_meas[joint]))
        return np.array(stamps), np.array(commands), np.array(measured)

    with record_move(setup_dir):
        try:
            for number, test in enumerate(tests, 1):
                print(
                    f"[{number}/{len(tests)}] {test.joint} at {math.degrees(test.operating):+.0f} deg, "
                    f"step {math.degrees(test.magnitude):+.0f} deg",
                    flush=True,
                )
                current = np.array(fresh_state(states, len(joints)).q_cmd, dtype=float)
                start, target = np.array(test.start), test.target
                if np.max(np.abs(start - current)) > 1e-3:
                    waypoints, dt_ns = ramped_waypoints(current, start, TRANSFER_SPEED, 0.3)
                    run_plan(waypoints, dt_ns, None, None)
                for direction, origin, goal in (("out", start, target), ("back", target, start)):
                    waypoints = step_waypoints(origin, goal)
                    reference = predicted_reference(waypoints, origin, max_speed, params, joints)
                    time_s, command, measured = run_plan(waypoints, round(STEP_DT_S * 1e9), reference, test.index)
                    records.append(Record(test, direction, time_s, command, measured))
        except BaseException:
            reply = node.call("hold")
            if not reply["ok"]:
                print(f"Hold request failed: {reply}")
            raise
    return records


# --- saving, fitting and reporting ----------------------------------------------------------------------------


def save(records: list[Record], path: Path, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for i, record in enumerate(records):
        arrays[f"time_{i}"] = record.time_s
        arrays[f"command_{i}"] = record.command
        arrays[f"measured_{i}"] = record.measured
    meta = [{"test": asdict(r.test), "direction": r.direction} for r in records]
    np.savez_compressed(path, meta=json.dumps({"source": source, "records": meta}), **arrays)
    print(f"saved {len(records)} steps: {path}")


def load(path: Path) -> tuple[list[Record], str]:
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    records = [
        Record(
            StepTest(**{**m["test"], "start": tuple(m["test"]["start"])}),
            m["direction"],
            data[f"time_{i}"],
            data[f"command_{i}"],
            data[f"measured_{i}"],
        )
        for i, m in enumerate(meta["records"])
    ]
    return records, meta["source"]


def report(records: list[Record], params: dict[str, tuple[float, float]]) -> str:
    """A fit per step, and per joint the spread of the fits across operating angles and magnitudes."""
    lines = ["joint          angle  step   dir    omega  zeta  delay ms  overshoot  rise ms  final deg  rmse deg"]
    by_joint: dict[str, list[Fit]] = {}
    for record in records:
        fit = fit_step(record.time_s, record.command, record.measured)
        by_joint.setdefault(record.test.joint, []).append(fit)
        lines.append(
            f"{record.test.joint:13s} {math.degrees(record.test.operating):+5.0f} "
            f"{math.degrees(record.test.magnitude):+5.0f}  {record.direction:4s}  {fit.omega:6.2f} {fit.zeta:5.2f} "
            f"{fit.delay * 1000:8.0f} {fit.overshoot:9.0%} {fit.rise_s * 1000:8.0f} {fit.final_error_deg:+9.2f} "
            f"{fit.rmse_deg:8.2f}"
        )
    lines += ["", "per joint: median [min-max] over its steps, against the current model (actuators_robotd.toml)"]
    for joint, fits in by_joint.items():

        def spread(values: list[float], scale: float = 1.0, digits: int = 2) -> str:
            values = np.array(values) * scale
            return f"{np.median(values):.{digits}f} [{values.min():.{digits}f}-{values.max():.{digits}f}]"

        omega, zeta = params[joint]
        lines.append(
            f"  {joint}: omega {spread([f.omega for f in fits])} rad/s (model {omega:.2f}), "
            f"zeta {spread([f.zeta for f in fits])} (model {zeta:.2f}), "
            f"delay {spread([f.delay for f in fits], 1000, 0)} ms, final error {spread([f.final_error_deg for f in fits])} deg"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", type=Path, default=Path("hardware/setups/so101"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--sim", action="store_true", help="run the steps in simulation, then fit")
    action.add_argument("--execute", action="store_true", help="run the steps on the arm (robotd in Hold), then fit")
    action.add_argument("--fit", type=Path, help="fit a saved run")
    parser.add_argument("--joints", nargs="+", help="joints to step (default: all)")
    parser.add_argument("--magnitudes-deg", nargs="+", type=float, default=list(DEFAULT_MAGNITUDES_DEG))
    parser.add_argument("--operating-fractions", nargs="+", type=float, default=list(DEFAULT_OPERATING_FRACTIONS))
    parser.add_argument("--base-pose", nargs="+", type=float, help="rad, every joint (default: arm raised, forward)")
    parser.add_argument("--limit-margin-deg", type=float, default=5.0, help="keep this far inside the joint limits")
    parser.add_argument(
        "--clearance-mm", type=float, default=10.0, help="keep links and the desk this far apart (robotd: 5)"
    )
    parser.add_argument("--out", type=Path, default=Path("hardware/outputs/system_id"))
    args = parser.parse_args()

    with (args.setup / "setup.toml").open("rb") as config:
        rig = tomllib.load(config)["robotd"]
    joints = rig["joints"]
    params = model_parameters(joints)
    if args.fit:
        records, source = load(args.fit)
        print(f"{source}: {len(records)} steps\n{report(records, params)}")
        return
    if max(args.magnitudes_deg) > 20:
        parser.error("keep steps at 20 deg or less: larger ones risk robotd's tracking-error fault")
    margin = math.radians(args.limit_margin_deg)
    lower = np.array(rig["plan"]["q_min"]) + margin
    upper = np.array(rig["plan"]["q_max"]) - margin
    base = np.array(args.base_pose or DEFAULT_BASE_POSE, dtype=float)
    if len(base) != len(joints):
        parser.error(f"--base-pose needs {len(joints)} angles")
    if np.any(base < lower) or np.any(base > upper):
        parser.error("the base pose is outside the joint limits less the margin")
    check = CollisionCheck(args.setup, rig["collision"], joints)
    clearance = Clearance(check, base, args.clearance_mm / 1000)
    close = {pair: d for pair, d in check.distances(base).items() if d < args.clearance_mm / 1000}
    if any(d < rig["collision"]["margin_mm"] / 1000 and "desk" not in pair for pair, d in close.items()):
        parser.error(f"links already closer than robotd's margin in the base pose: {close}")
    for pair, distance in close.items():
        print(f"in the base pose {pair} are {distance * 1000:.0f} mm apart: they may come no closer")
    tests, skipped = design_tests(
        joints,
        args.joints or joints,
        base,
        lower,
        upper,
        tuple(args.operating_fractions),
        tuple(math.radians(m) for m in args.magnitudes_deg),
        clearance,
    )
    seconds = len(tests) * (SETTLE_S * 3 + 2 * 63 * STEP_DT_S + 1.0)
    print(f"{len(tests)} step tests (out and back), about {seconds / 60:.0f} min; {len(skipped)} skipped:")
    for line in skipped:
        print(f"  skipped {line}")
    if not (args.sim or args.execute):
        return
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.sim:
        records = run_in_sim(tests, joints, base, rig["safety"]["max_speed_rad_s"])
        path = args.out / f"sim-{stamp}.npz"
    else:
        records = run_on_robot(tests, joints, rig, args.setup, params)
        path = args.out / f"robot-{stamp}.npz"
    save(records, path, "sim" if args.sim else "robot")
    text = report(records, params)
    path.with_suffix(".txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
