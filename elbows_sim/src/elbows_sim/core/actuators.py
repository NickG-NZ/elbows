"""Actuator models, described independently of any simulator.

One dataclass per physical kind of actuator. Each backend translates every kind it supports
(`backends/mujoco_actuators.py`) and raises NotImplementedError for the rest. In files, a table's
`type` key picks the kind (see `elbows_sim.formats.actuators`).

Kinds so far:
    DCMotor        torque-commanded DC motor (brushed, or BLDC under FOC) after its gearbox
    PositionServo  DCMotor with a position loop: hobby and bus servos (STS3215, Dynamixel)

To add one (hydraulic cylinder, series-elastic, ...): subclass Actuator, give it a `type`, list it in
TYPES, and add a case to each backend's translation.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import ClassVar


@dataclass(frozen=True, kw_only=True)
class Actuator:
    """Drivetrain properties shared by every kind, as seen at the joint."""

    type: ClassVar[str]
    armature: float = 0.0  # kg·m², reflected rotor inertia
    damping: float = 0.0  # N·m·s/rad, viscous friction (gearbox)
    frictionloss: float = 0.0  # N·m, dry friction
    source: str = ""  # where the numbers come from

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (int, float)) and v < 0:
                raise ValueError(f"{type(self).__name__}.{f.name} must be >= 0, got {v}")


@dataclass(frozen=True, kw_only=True)
class DCMotor(Actuator):
    """A DC motor at a fixed supply voltage; the action is a torque command.

        torque = clip(command, -torque_limit * stall_torque, +torque_limit * stall_torque) - (back_emf_damping + damping) * qd

    The back-EMF term gives the linear torque-speed curve: full torque at rest, none at
    `no_load_speed`, so a saturated, unloaded joint tops out there. `torque_limit` is a driver's output cap (a
    fraction of stall, e.g. a servo's Torque_Limit register); it doesn't change the motor's speed curve.
    """

    type: ClassVar[str] = "dc_motor"
    stall_torque: float  # N·m
    no_load_speed: float  # rad/s
    torque_limit: float = 1.0  # fraction of stall_torque the driver allows

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.stall_torque <= 0 or self.no_load_speed <= 0:
            raise ValueError("stall_torque and no_load_speed must be > 0")
        if not 0 < self.torque_limit <= 1:
            raise ValueError(f"torque_limit must be in (0, 1], got {self.torque_limit}")

    @property
    def max_torque(self) -> float:
        return self.torque_limit * self.stall_torque

    @property
    def back_emf_damping(self) -> float:
        return self.stall_torque / self.no_load_speed


@dataclass(frozen=True, kw_only=True)
class PositionServo(DCMotor):
    """A DCMotor driven by a position loop; the action is a target position across the joint's
    command range [lo, hi].

        command = kp * (setpoint - q) - kv * qd

    The setpoint moves toward the target at up to `max_speed`, accelerating and braking at up to
    `max_acceleration`, then through a second-order response (`response_frequency`, `response_damping`): see
    `elbows_sim.core.setpoint`. 0 turns each off, so by default the setpoint is the target.

    `action_origin` says what a normalised action a in [-1, 1] means:
      "middle"  target = (lo + hi)/2 + a * (hi - lo)/2: the range's middle at 0, one gain throughout.
      "zero"    target = a * hi for a >= 0, -a * lo for a < 0: 0 rad at 0, the limits at +-1, so each side
                has its own gain. Needs lo < 0 < hi. Suits joints whose zero pose matters and whose range
                is roughly symmetric; a lopsided range (a gripper's) gets very different gains either side.
    """

    type: ClassVar[str] = "position_servo"
    ORIGINS: ClassVar[tuple[str, ...]] = ("middle", "zero")
    kp: float  # N·m/rad
    kv: float = 0.0  # N·m·s/rad, derivative gain of the loop
    action_origin: str = "middle"
    max_speed: float = 0.0  # rad/s of the setpoint; 0: unlimited
    max_acceleration: float = 0.0  # rad/s² of the setpoint; 0: unlimited
    response_frequency: float = 0.0  # rad/s, natural frequency of the response stage; 0: none
    response_damping: float = 1.0  # damping ratio of the response stage

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.action_origin not in self.ORIGINS:
            raise ValueError(f"PositionServo.action_origin must be one of {self.ORIGINS}, got {self.action_origin!r}")


TYPES: dict[str, type[Actuator]] = {cls.type: cls for cls in (DCMotor, PositionServo)}
