"""Procedural free-space motion bank for the tracking benchmark. All times are control ticks."""

from dataclasses import dataclass

import torch
from elbows_sim.core.kinematics import UrdfKinematics
from elbows_sim.core.spec import SceneSpec
from elbows_sim.formats.urdf import urdf_joints
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_motions import FAMILIES, MotionBank
from torch import Tensor

MAX_STEPS = 520
SETTLE = 30
TRAIN_CLIPS = 12_288


@dataclass(frozen=True)
class Clips(MotionBank):
    length: Tensor
    reveal: Tensor  # at this tick a previously stationary preview gets a new continuation
    stress: Tensor


def translate(q: Tensor, offset: Tensor, fk: UrdfKinematics) -> Tensor:
    """Solve for pan, shoulder and elbow at fixed pitch and roll. Reject unreachable targets."""
    basis = q.new_tensor([[1, 0, 0, 0, 0, 0], [0, 1, 0, -1, 0, 0], [0, 0, 1, -1, 0, 0]])

    def xyz(joints: Tensor) -> Tensor:
        return fk.transforms(joints)[GRIPPER_FRAME][:, :3, 3]

    target = xyz(q) + offset
    for _ in range(6):
        pos = xyz(q)
        probes = xyz((q[:, None] + 0.001 * basis).flatten(0, 1)).reshape(-1, 3, 3)
        jac = ((probes - pos[:, None]) * 1000).transpose(1, 2)
        step = torch.linalg.solve_ex(jac, target - pos).result
        q = q + step.clamp(-0.45, 0.45) @ basis
    return q.masked_fill((xyz(q) - target).norm(dim=1, keepdim=True) > 0.0005, float("nan"))


def waypoints(family: str, n: int, rng: torch.Generator, fk: UrdfKinematics) -> tuple[Tensor, Tensor]:
    """Return padded waypoints and the actual number of segments in each path."""

    def sample(lo: float, hi: float) -> Tensor:
        return lo + (hi - lo) * torch.rand(n, generator=rng)

    if family == "general":
        lo = torch.tensor([-0.95, -0.88, -0.05, 0.80, -1.0, 0.12])
        hi = torch.tensor([0.95, -0.39, 0.40, 1.46, 1.0, 1.1])
        return lo + (hi - lo) * torch.rand(n, 10, 6, generator=rng), torch.randint(1, 10, (n,), generator=rng)

    yaw, roll = sample(-0.6, 0.6), sample(-0.65, 0.65)
    opened, closed = sample(0.65, 1.08), sample(0.09, 0.28)

    def with_grip(q: Tensor, grip: Tensor) -> Tensor:
        return torch.cat([q[:, :5], grip[:, None]], 1)

    def above(q: Tensor) -> Tensor:
        lifted = q.clone()
        lifted[:, 1:4] = torch.stack([sample(-0.81, -0.57), sample(0.06, 0.30), sample(1.15, 1.42)], 1)
        return lifted

    if family == "pick_place":

        def grasp(pan: Tensor) -> Tensor:
            reach = sample(-0.13, 0.13)
            return torch.stack(
                [pan, sample(-0.41, -0.21) + reach, 0.42 - reach, sample(1.29, 1.41), sample(-0.65, 0.65), closed], 1
            )

        start = grasp(yaw)
        end = grasp(yaw - yaw.sign() * sample(0.32, 1.32))
        approach, release = with_grip(start, opened), with_grip(end, opened)
        points = [above(approach), approach, start, above(start), above(end), end, release, above(release)]
    else:
        # Specify a horizontal handle path in metres. IK fits the start, midpoint and end.
        lift = sample(-0.33, -0.11) if family == "door" else sample(-0.12, 0.05)
        elbow = sample(-0.38, -0.02) - lift
        start = torch.stack([yaw, lift, elbow, sample(1.09, 1.26), roll, closed], 1)
        if family == "door":
            radius = sample(0.09, 0.21)
            angle = sample(0.45, 1.10) * sample(-1, 1).sign()
        elif family == "drawer":
            stroke, direction = sample(0.035, 0.092), sample(-0.48, 0.48)
        else:
            raise ValueError(f"Unknown family {family!r}")

        def pull(fraction: float) -> Tensor:
            if family == "door":
                forward = radius * ((angle * fraction).cos() - 1)
                side = radius * (angle * fraction).sin()
            else:
                forward = -stroke * fraction * direction.cos()
                side = stroke * fraction * direction.sin()
            offset = torch.stack(
                [
                    forward * yaw.cos() + side * yaw.sin(),
                    -forward * yaw.sin() + side * yaw.cos(),
                    torch.zeros_like(yaw),
                ],
                1,
            )
            return translate(start, offset, fk)

        middle, end = pull(0.5), pull(1.0)
        approach, release = with_grip(start, opened), with_grip(end, opened)
        points = [above(approach), approach, start, middle, end, release, above(release)]
    return torch.stack(points, 1), torch.full((n,), len(points) - 1)


def interpolate(
    points: Tensor, duration: Tensor, pauses: Tensor, blend: Tensor, dt: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Quintic Hermite splines with zero knot acceleration and monotone through velocities."""
    seconds = duration[..., None] * dt
    slopes = points.diff(dim=1) / seconds
    before, after = slopes[:, :-1], slopes[:, 1:]
    through = before.sign() * torch.minimum(before.abs(), after.abs())
    velocity = torch.zeros_like(points)
    velocity[:, 1:-1] = torch.where(blend[..., None] & (before * after > 0), through, 0)
    d = points.diff(dim=1)
    v0, v1 = velocity[:, :-1] * seconds, velocity[:, 1:] * seconds
    a = 10 * d - 6 * v0 - 4 * v1
    b = -15 * d + 8 * v0 + 7 * v1
    c = 6 * d - 3 * v0 - 3 * v1
    # During a pause keep the previous segment at s=1 until the next departure.
    ends = (duration + pauses).cumsum(1)
    ticks = torch.arange(MAX_STEPS + 1).expand(len(points), -1).contiguous()
    seg = torch.searchsorted(ends[:, :-1].contiguous(), ticks, right=True)
    idx = torch.arange(len(points))[:, None], seg
    start = (ends - duration - pauses)[idx]
    t = seconds[idx]
    s = ((ticks - start) / duration[idx]).clamp(0, 1)[..., None]
    a, b, c, v = a[idx], b[idx], c[idx], v0[idx]
    q = points[idx] + s * (v + s**2 * (a + s * (b + s * c)))
    dq = (v + s**2 * (3 * a + s * (4 * b + s * 5 * c))) / t
    ddq = (s * (6 * a + s * (12 * b + s * 20 * c))) / t.square()
    held = s == 1
    return torch.where(held, points[:, 1:][idx], q), dq.masked_fill(held, 0), ddq.masked_fill(held, 0)


def candidates(family: str, n: int, stress: bool, rng: torch.Generator, fk: UrdfKinematics, dt: float):
    points, count = waypoints(family, n, rng, fk)
    segments = points.shape[1] - 1
    rows = torch.arange(n)
    leg = torch.arange(segments)
    # Some requests end early. Others first ask for a stop, then supply a continuation at rest.
    cut = 1 + (torch.rand(n, generator=rng) * (count - 1)).long()
    mode = torch.rand(n, generator=rng)
    if not stress:
        count = torch.where(mode < 0.12, cut, count)
    switch = (cut < count) & (stress | (mode < 0.40))
    active = leg < count[:, None]
    points = torch.where(
        torch.arange(segments + 1)[None, :, None] <= count[:, None, None], points, points[rows, count][:, None]
    )
    # Give larger moves more time before the exact per-joint checks on the sampled commands.
    delta = points.diff(dim=1).abs().amax(-1)
    minimum = (35 * delta.pow(1 / 3)).ceil().clamp(20, 80)
    fraction = torch.rand(n, segments, generator=rng)
    if stress:
        fraction = fraction * 0.18  # near the fast end of the feasible range
    duration = (minimum + (81 - minimum) * fraction).long()
    pauses = torch.randint(0, 41, (n, segments), generator=rng)
    pauses *= (torch.rand(n, segments, generator=rng) < 0.22) & (leg + 1 < count[:, None])
    blend = torch.rand(n, segments - 1, generator=rng) < 0.65
    blend &= (pauses[:, :-1] == 0) & (leg[:-1] + 1 < count[:, None])
    blend &= ~(switch[:, None] & (leg[:-1] + 1 == cut[:, None]))
    ends = ((duration + pauses) * active).cumsum(1)
    length = ends[:, -1] + SETTLE
    reveal = torch.where(switch, ends[rows, cut - 1], 0)
    q, dq, ddq = interpolate(points, duration, pauses, blend, dt)
    return q, dq, ddq, length, reveal


def build_clips(scene: SceneSpec, family: str, seed: int, device: torch.device, count: int) -> Clips:
    """Generate from a seed in bounded batches. Half the evaluation clips stress timing and servos."""
    robot = scene.robot
    assert robot is not None
    rng = torch.Generator().manual_seed(seed)
    fk = UrdfKinematics(robot.urdf, scene.actuated_joints)
    servos = [robot.actuators[name] for name in scene.actuated_joints]
    omega = torch.tensor([s.response_frequency for s in servos])
    damping = torch.tensor([s.response_damping for s in servos])
    speed_limit = torch.tensor([s.max_speed for s in servos])
    joints = urdf_joints(robot.urdf)
    lower = torch.tensor([j.lower for j in joints])
    upper = torch.tensor([j.upper for j in joints])
    dt = scene.control_dt
    shape = (count, MAX_STEPS + 1)
    bank = Clips(
        torch.empty(*shape, 12, device=device),
        torch.empty(*shape, 6, device=device),
        torch.empty(*shape, 4, 4, device=device),
        torch.empty(shape, device=device),
        torch.empty(count, dtype=torch.long, device=device),
        torch.empty(count, dtype=torch.long, device=device),
        torch.empty(count, dtype=torch.bool, device=device),
    )
    if family == "mixed":
        part = count // 6
        groups = [(name, count - 3 * part if name == "general" else part, False) for name in FAMILIES]
    else:
        groups = [(family, count - count // 2, False), (family, count // 2, True)]

    cursor = 0
    for name, wanted, stress in groups:
        stop = cursor + wanted
        attempts = 0
        while cursor < stop:
            size = min(256, max(32, 2 * (stop - cursor)))
            attempts += size
            if attempts > max(2048, 32 * wanted):
                raise RuntimeError(f"Too few feasible {name} clips, accepted {cursor - stop + wanted}/{wanted}")
            q, dq, ddq, length, reveal = candidates(name, size, stress, rng, fk, dt)
            command = q + 2 * damping / omega * dq + ddq / omega.square()
            valid = length <= MAX_STEPS
            valid &= ((q >= lower) & (q <= upper) & (command >= lower) & (command <= upper)).all((1, 2))
            valid &= (dq.abs() <= speed_limit).all((1, 2))
            valid &= (command.diff(dim=1).abs() <= dt * speed_limit).all((1, 2))
            idx = valid.nonzero().flatten()[: stop - cursor]
            if not len(idx):
                continue
            poses = torch.cat(
                [fk.transforms(batch)[GRIPPER_FRAME] for batch in q[idx].flatten(0, 1).to(device).split(32768)]
            )
            poses = poses.reshape(len(idx), MAX_STEPS + 1, 4, 4)
            clear = poses[:, :, 2, 3].amin(1) >= 0.035
            idx = idx[clear.cpu()]
            dest = slice(cursor, cursor + len(idx))
            bank.reference[dest] = torch.cat([q[idx], dq[idx]], -1)
            bank.command[dest] = command[idx]
            bank.pose[dest] = poses[clear]
            xyz = bank.pose[dest, :, :3, 3]
            bank.speed[dest] = xyz.diff(dim=1, prepend=xyz[:, :1]).norm(dim=-1) / dt
            bank.length[dest], bank.reveal[dest], bank.stress[dest] = length[idx], reveal[idx], stress
            cursor += len(idx)
    return bank
