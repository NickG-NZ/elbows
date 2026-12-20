"""Run the catch-roll policy on the SO-101 through robotd: the scene camera and robot state in, plans out. Needs the
robotd bindings (`uv sync --extra robot`), robotd running with the scene camera, a camera calibration
(`.notes/handoff-camera-calibration.md`) and the segmenter's CoreML export.

    uv sync --extra robot                                              # build first, then run without syncing
    uv run --no-sync elbows-so101-catch-roll runs/catch_roll/warp_v10/v10-16k-s0 \\
        --calibration hardware/setups/so101/calibration/scene_camera.toml \\
        --segmenter runs/perception/segmenter_v1/segmenter.mlpackage --object 55,50 --dry-run
    ... --object 55,50 --episodes 5 --record runs/catch_roll/real/tape

The object is given by its measured diameter and length in mm (the policy is told its size, not its mass).

Each episode: the arm must start near the ready pose it trained from (`--go-ready` moves it there slowly first). The
node watches the camera, tracking the object, and starts the policy once the object rolls faster than
`--start-speed`, as training's episodes start with the object rolling. The policy then runs for `--episode-seconds`
(training's 4 s), or until the object has gone unseen for `--lost-seconds`; then robotd holds the arm where it is.
Before the next episode it asks for Enter (`--yes` skips this), since the arm may rest against the object.

Before it enables robotd or sends anything it shows robotd's mode, the pose and the object, and waits for Enter.
Ctrl-C puts robotd in Hold. `--dry-run` runs everything (camera, tracker, policy) but logs the plans instead of
sending them: use it to check detection and tracking with the arm still, rolling the object by hand.

Plans are made as by the SO-101 pose node (`so101_pose/robotd.py`): on the first robot state of each 50 Hz control
period, from robotd's commanded pose to the policy's targets one control step later, held for `--hold-steps` more,
each step at most `--max-step` rad from the commanded pose (0.08 rad per 20 ms: the 4 rad/s the policy trained
under). Every plan is recorded on `policy_prediction` with the camera frame it used. `--record DIR` also saves each
episode's frames, detections, tracker states and plans (`episode_NNN.npz`), which
`scripts/so101_catch_roll/overlay.py` turns into a video of what the tracker saw.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from elbows_sim.tasks.so101_catch_roll import READY_POSE

from elbows_rt import MAX_WAYPOINTS, ImageSubscriber, JointState, Node, Plan

from ...perception import CameraModel
from ...perception.segmenter import CoreMLSegmenter
from ...rl import MLPPolicy
from ..diagnostics import policy_diagnostics
from ..joints import JointOrder
from ..so101_pose.robotd import PlanMaker, RunOptions, StateReader, ensure_enabled, hold
from .controller import CatchRollController, Cylinder, trained_tracker_config

CAMERA_TIMEOUT_S = 1.0
READY_PLAN_STEPS = 50  # waypoints of the move to the ready pose


@dataclass
class CatchRollOptions:
    camera: str = "scene_camera"  # robotd's camera device
    episodes: int = 1
    episode_seconds: float = 4.0  # training's episode length
    start_speed: float = 0.1  # m/s: the policy starts once the object rolls this fast
    lost_seconds: float = 0.5  # end an episode once the object has gone unseen this long
    ready_tolerance: float = 0.15  # rad on any joint: training started within this of the ready pose
    go_ready: bool = False  # move to the ready pose slowly before each episode
    ready_speed: float = 0.5  # rad/s for that move
    record: Path | None = None
    policy: str = ""  # the run it came from, saved with recordings
    run: RunOptions = field(default_factory=lambda: RunOptions(max_step=0.08, hold_steps=5))


@dataclass
class EpisodeRecord:
    """What one episode saw and did, saved with `--record`."""

    frames: list[np.ndarray] = field(default_factory=list)
    frame_times: list[float] = field(default_factory=list)
    # box (4), score, mask pixels, visible fraction of the silhouette, measured position (2); NaN if none
    detections: list[np.ndarray] = field(default_factory=list)
    tracker_states: list[np.ndarray] = field(default_factory=list)  # 13, NaN before the first detection
    step_times: list[float] = field(default_factory=list)
    joint_positions: list[np.ndarray] = field(default_factory=list)
    targets: list[np.ndarray] = field(default_factory=list)  # the policy's, before step limiting

    def save(
        self, path: Path, controller: CatchRollController, policy: str, start_time: float | None, end_reason: str
    ) -> None:
        camera = controller.camera
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            frames=np.stack(self.frames) if self.frames else np.zeros((0, camera.height, camera.width, 3), np.uint8),
            frame_times=np.array(self.frame_times),
            detections=np.array(self.detections).reshape(-1, 9),
            tracker_states=np.array(self.tracker_states).reshape(-1, 13),
            step_times=np.array(self.step_times),
            joint_positions=np.array(self.joint_positions),
            targets=np.array(self.targets),
            start_time=np.nan if start_time is None else start_time,
            end_reason=end_reason,
            K=camera.K,
            dist=camera.dist,
            rotation=camera.rotation,
            position=camera.position,
            object_diameter=controller.cylinder.diameter,
            object_length=controller.cylinder.length,
            policy=policy,
            occlusion_std=controller.occlusion_std,
        )


class Episode:
    """One episode's phases: watching for the object to roll, acting, done. Fed camera frames and robot states;
    returns the plans to send."""

    def __init__(
        self,
        controller: CatchRollController,
        plans: PlanMaker,
        joint_order: JointOrder,
        options: CatchRollOptions,
        logger: logging.Logger,
    ):
        self.controller = controller
        self.plans = plans
        self.joint_order = joint_order
        self.options = options
        self.logger = logger
        self.phase = "watching"
        self.start_time: float | None = None
        self.last_seen: float | None = None
        self.last_frame_stamp_ns = 0
        self.last_acted_ns: int | None = None
        self.previous_stamp_ns: int | None = None
        self.end_reason = ""
        self.record = EpisodeRecord() if options.record else None
        controller.forget()

    def see(self, rgb: np.ndarray, stamp_ns: int) -> None:
        """A camera frame, stamped by robotd on CLOCK_MONOTONIC as it arrived."""
        now = stamp_ns * 1e-9
        detection = self.controller.see(rgb, now)
        self.last_frame_stamp_ns = stamp_ns
        if detection is not None:
            self.last_seen = now
        if self.record is not None:
            self.record.frames.append(rgb)
            self.record.frame_times.append(now)
            row = np.full(9, np.nan)
            if detection is not None:
                visible = self.controller.last_visible
                measured = self.controller.last_measurement
                row = np.array(
                    [
                        *detection.box,
                        detection.score,
                        detection.mask.sum(),
                        np.nan if visible is None else visible,
                        *(measured if measured is not None else (np.nan, np.nan)),
                    ]
                )
            self.record.detections.append(row)
            state = self.controller.object_state()
            self.record.tracker_states.append(np.full(13, np.nan) if state is None else state)

    def step(self, state: JointState) -> tuple[Plan, dict] | None:
        """The plan for this robot state, if the policy acts on it."""
        now = state.stamp_ns * 1e-9
        if self.phase == "watching":
            speed = self.controller.object_speed()
            if speed is None or speed < self.options.start_speed:
                return None
            self.phase = "acting"
            self.start_time = now
            self.controller.begin(self.joint_order.to_policy(state.q_meas))
            self.logger.info(
                "Object rolling at %.2f m/s: policy on", speed, extra={"fields": {"event": "episode_start"}}
            )
        if self.phase != "acting":
            return None
        if now - self.start_time >= self.options.episode_seconds:
            return self._end("time")
        if self.last_seen is None or now - self.last_seen > self.options.lost_seconds:
            return self._end("object lost")
        # robotd's cycle, from consecutive states: act within half a cycle of each control period's start.
        cycle_ns = 0 if self.previous_stamp_ns is None else state.stamp_ns - self.previous_stamp_ns
        self.previous_stamp_ns = state.stamp_ns
        if self.last_acted_ns is not None and state.stamp_ns - self.last_acted_ns < self.plans.dt_ns - cycle_ns // 2:
            return None
        self.last_acted_ns = state.stamp_ns
        plan, prediction = self.plans.next_plan(state)
        prediction["context"]["camera_stamps"] = {self.options.camera: self.last_frame_stamp_ns}
        if self.record is not None:
            self.record.step_times.append(now)
            self.record.joint_positions.append(self.joint_order.to_policy(state.q_meas))
            self.record.targets.append(np.asarray(prediction["actions"][0]))
        return plan, prediction

    def _end(self, reason: str) -> None:  # no plan
        self.phase = "done"
        self.end_reason = reason

    def summary(self) -> dict:
        state = self.controller.object_state()
        return {
            "reason": self.end_reason,
            "object_position": None if state is None else state[:2].round(3).tolist(),
            "object_speed": self.controller.object_speed(),
        }


def load_controller(
    run: str, calibration: str, segmenter: str, cylinder: Cylinder, occlusion_std: float = 0.12
) -> CatchRollController:
    path = Path(run)
    policy, checkpoint = MLPPolicy.load(path / "policy.pt" if path.is_dir() else path)
    task_kwargs = dict(checkpoint["recipe"]["task_kwargs"])
    return CatchRollController(
        policy,
        task_kwargs,
        CameraModel.from_toml(calibration),
        CoreMLSegmenter(segmenter),
        cylinder,
        trained_tracker_config(checkpoint),
        occlusion_std=occlusion_std,
    )


class Camera:
    """robotd's frames from one camera, each new one once."""

    def __init__(self, subscriber: ImageSubscriber):
        self.subscriber = subscriber
        self.last_seq: int | None = None
        self.last_new = time.monotonic()

    def new_frame(self):
        frame = self.subscriber.latest()
        if frame is None or frame.seq == self.last_seq:
            if time.monotonic() - self.last_new > CAMERA_TIMEOUT_S:
                raise SystemExit(f"no camera frame for {CAMERA_TIMEOUT_S} s; is robotd running the camera?")
            return None
        self.last_seq = frame.seq
        self.last_new = time.monotonic()
        return frame


def far_from_ready(joint_order: JointOrder, state: JointState) -> float:
    """The largest joint distance (rad) from the ready pose the policy trained from."""
    return float(np.abs(joint_order.to_policy(state.q_meas) - np.array(READY_POSE)).max())


def go_ready(node: Node, states: StateReader, joint_order: JointOrder, options: CatchRollOptions, logger) -> None:
    """Move to the ready pose at `ready_speed`, in one plan from robotd's commanded pose, and wait until there."""
    state = states.next()
    start = state.q_cmd
    goal = joint_order.to_robot(np.array(READY_POSE), start)
    duration = max(float(np.abs(goal - start).max()) / options.ready_speed, 0.1)
    steps = READY_PLAN_STEPS
    dt = duration / steps
    fractions = np.linspace(0.0, 1.0, steps + 1)[:, None]
    # Within robotd's waypoint limit: the move, then the goal held a while.
    waypoints = np.concatenate(
        [start + fractions * (goal - start), np.repeat(goal[None], MAX_WAYPOINTS - 1 - steps, 0)]
    )
    plan = Plan(
        int(time.time() * 1000),
        t0_ns=state.stamp_ns,
        obs_stamp_ns=state.stamp_ns,
        dt_ns=round(dt * 1e9),
        waypoints=waypoints.astype(np.float32),
    )
    logger.info("Moving to the ready pose (%.1f s)", steps * dt, extra={"fields": {"event": "go_ready"}})
    node.publisher("plan").publish(plan)
    deadline = time.monotonic() + steps * dt + 2.0
    while time.monotonic() < deadline:
        if far_from_ready(joint_order, states.next()) < options.ready_tolerance / 2:
            return
    raise SystemExit("didn't reach the ready pose; holding")


def ask(prompt: str) -> None:
    try:
        input(prompt)
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\ncancelled") from None


def run_episode(
    node: Node,
    states: StateReader,
    camera: Camera,
    episode: Episode,
    publisher,
    predictions,
) -> None:
    """Feed frames and states to the episode until it's done, sending its plans."""
    while episode.phase != "done":
        frame = camera.new_frame()
        if frame is not None:
            episode.see(frame.rgb, frame.stamp_ns)
        state = states.next()
        if publisher is not None and state.mode in ("disabled", "fault"):
            raise SystemExit(f"robotd went {state.mode}; stopping")
        step = episode.step(state)
        if step is None:
            continue
        plan, prediction = step
        if publisher is None:
            prediction["context"]["outcome"] = "dry_run"
        else:
            publisher.publish(plan)
            prediction["context"]["outcome"] = "published"
        predictions.publish(prediction)


def run(controller: CatchRollController, options: CatchRollOptions) -> None:
    run_options = options.run
    node = Node(run_options.robot, "so101-catch-roll-policy", remote=run_options.remote)
    with policy_diagnostics(node, __name__, "SO-101 catch-roll") as logger:
        reason = "completed"
        try:
            _run(controller, options, node, logger)
        except KeyboardInterrupt:
            reason = "interrupted"
        finally:
            if not run_options.dry_run:
                hold(node, logger)
            logger.info("Policy stopped (%s)", reason, extra={"fields": {"event": "policy_stopped", "reason": reason}})


def _run(controller: CatchRollController, options: CatchRollOptions, node: Node, logger: logging.Logger) -> None:
    run_options = options.run
    states = StateReader(node.subscriber("state"))
    camera = Camera(node.subscriber(f"camera/{options.camera}"))
    joint_order = JointOrder(controller.joints, node.call("describe")["joints"])
    plans = PlanMaker(controller, joint_order, run_options)
    cylinder = controller.cylinder
    logger.info(
        "Configured: %s mode, object %.0f x %.0f mm, joints %s, %.0f Hz, max step %.3f rad",
        "dry-run" if run_options.dry_run else "execute",
        1000 * cylinder.diameter,
        1000 * cylinder.length,
        controller.joints,
        1 / controller.control_dt,
        run_options.max_step,
        extra={
            "fields": {
                "event": "policy_configured",
                "prediction_run_id": plans.run_id,
                "object_mm": [1000 * cylinder.diameter, 1000 * cylinder.length],
                "max_step_rad": run_options.max_step,
                "execute": not run_options.dry_run,
            }
        },
    )
    publisher = None if run_options.dry_run else node.publisher("plan")
    predictions = node.publisher("policy_prediction")
    for number in range(options.episodes):
        state = states.next()
        distance = far_from_ready(joint_order, state)
        if not run_options.dry_run:
            pose = np.degrees(joint_order.to_policy(state.q_meas)).round(1)
            logger.info(
                "Episode %d of %d. robotd is %s; pose %s deg, %.2f rad from ready",
                number + 1,
                options.episodes,
                state.mode,
                pose,
                distance,
                extra={"fields": {"event": "episode_confirmation", "pose_deg": pose.tolist()}},
            )
            if not run_options.yes:
                ask("Press Enter to arm the policy (it starts when the object rolls; Ctrl-C cancels): ")
            ensure_enabled(node, states, run_options.enable, logger)
            if distance > options.ready_tolerance:
                if not options.go_ready:
                    raise SystemExit(
                        f"the arm is {distance:.2f} rad from the ready pose it trained from; use --go-ready"
                    )
                go_ready(node, states, joint_order, options, logger)
        logger.info("Watching for the object to roll", extra={"fields": {"event": "watching"}})
        episode = Episode(controller, plans, joint_order, options, logger)
        run_episode(node, states, camera, episode, publisher, predictions)
        if publisher is not None:
            hold(node, logger)
        summary = episode.summary()
        logger.info(
            "Episode %d ended (%s): %s",
            number + 1,
            summary["reason"],
            summary,
            extra={"fields": {"event": "episode_end", **summary}},
        )
        if episode.record is not None:
            path = options.record / f"episode_{number:03d}.npz"
            episode.record.save(path, controller, options.policy, episode.start_time, summary["reason"])
            logger.info("Saved %s", path, extra={"fields": {"event": "episode_saved", "path": str(path)}})


def parse_object(text: str) -> Cylinder:
    diameter, length = (float(v) / 1000 for v in text.split(","))
    return Cylinder(diameter=diameter, length=length)


def main() -> None:
    parser = argparse.ArgumentParser(prog="elbows-so101-catch-roll", description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help="a training run directory (or its policy.pt)")
    parser.add_argument("--calibration", required=True, help="the scene camera's calibration TOML")
    parser.add_argument("--segmenter", required=True, help="the segmenter's CoreML export (.mlpackage)")
    parser.add_argument("--object", required=True, type=parse_object, metavar="D,L", help="diameter,length in mm")
    parser.add_argument("--robot", default="so101")
    parser.add_argument("--remote", default=None, help="robotd's Zenoh endpoint (camera frames need a local robotd)")
    parser.add_argument("--camera", default="scene_camera", help="robotd's camera device")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--episode-seconds", type=float, default=4.0)
    parser.add_argument("--start-speed", type=float, default=0.1, help="m/s that starts the policy")
    parser.add_argument("--lost-seconds", type=float, default=0.5)
    parser.add_argument("--go-ready", action="store_true", help="move slowly to the ready pose before each episode")
    parser.add_argument("--max-step", type=float, default=0.08, help="rad per 20 ms step (0.08 = 4 rad/s)")
    parser.add_argument("--hold-steps", type=int, default=5)
    parser.add_argument("--record", type=Path, default=None, help="save each episode here")
    parser.add_argument(
        "--occlusion-std",
        type=float,
        default=0.12,
        help="m of position error per hidden fraction of the object's silhouette (0: trust every detection)",
    )
    parser.add_argument("--dry-run", action="store_true", help="log plans, command nothing")
    parser.add_argument("--enable", action="store_true", help="enable robotd if it is disabled")
    parser.add_argument("--yes", action="store_true", help="don't ask for Enter before each episode")
    args = parser.parse_args()

    controller = load_controller(args.run, args.calibration, args.segmenter, args.object, args.occlusion_std)
    options = CatchRollOptions(
        camera=args.camera,
        episodes=args.episodes,
        episode_seconds=args.episode_seconds,
        start_speed=args.start_speed,
        lost_seconds=args.lost_seconds,
        go_ready=args.go_ready,
        record=args.record,
        policy=args.run,
        run=RunOptions(
            robot=args.robot,
            remote=args.remote,
            max_step=args.max_step,
            hold_steps=args.hold_steps,
            dry_run=args.dry_run,
            enable=args.enable,
            yes=args.yes,
        ),
    )
    run(controller, options)


if __name__ == "__main__":
    main()
