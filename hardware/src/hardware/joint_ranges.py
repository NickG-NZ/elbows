"""Joint centering and range calibration for a Feetech servo arm (SO-101), by hand.

With torque off you hold the arm in its zero pose (each joint mid-range, the zero of
`so101_new_calib.urdf`), then move every joint through its full range while positions stream, then move
each joint a little in its positive direction to check which motors turn the other way.

    uv run calibrate-joints --setup hardware/setups/so101                 # record, then save
    uv run calibrate-joints --setup hardware/setups/so101 --write-servos  # also centre the servos
    uv run calibrate-joints --setup hardware/setups/so101 --check         # live angles from the saved file

`--write-servos` centres each servo like LeRobot does: it writes Homing_Offset to EEPROM so the zero pose
reads 2048 (half a turn from the 0/4095 wrap, so no joint's range crosses it), then writes the measured
range as the servo's position limits. Without it nothing is written to the servos.

Saved as kind `joint_ranges`, version 1, at `<setup>/calibration/<device>/joint_ranges.toml`. `[data]`:

    joints, ids        joint names and servo IDs, in order
    homing_offset      the servo's Homing_Offset register when calibrated
    center             Present_Position at the zero pose
    min, max           Present_Position extremes, unwrapped around `center` (outside 0..4095 if the range
                       crosses the wrap, which only happens without --write-servos)
    ticks_per_rev      4096

Everything above is in motor ticks. Joint direction is a setup parameter, not calibration: the device
table's `inverted = [...]` lists joints whose motor turns opposite to the joint's positive direction
(the URDF's), and the direction step checks it. Joint angle (rad) = s * wrap(position - center) * 2π /
ticks_per_rev, with s = -1 for inverted joints, else +1, and wrap into [-ticks/2, ticks/2).
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import feetech
from .calibration import Calibration
from .feetech import TICKS_PER_REV, FeetechBus
from .setup import Setup

KIND, VERSION = "joint_ranges", 1
DRIVER = "feetech"  # the `driver` of the setup.toml table this calibrates
HALF = TICKS_PER_REV // 2
SO101_MOTORS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}
MIN_EXPECTED_RANGE_DEG = 20.0
MIN_DIRECTION_MOVE_DEG = 10.0
# Positive direction of each SO-101 joint (so101_new_calib.urdf), from its zero pose: upper arm vertical,
# forearm pointing forward.
SO101_POSITIVE = {
    "shoulder_pan": "clockwise seen from above (gripper swings to the robot's right)",
    "shoulder_lift": "tilting the upper arm forward",
    "elbow_flex": "lowering the forearm",
    "wrist_flex": "tipping the gripper down",
    "wrist_roll": "counter-clockwise, looking along the forearm from the base toward the gripper",
    "gripper": "opening",
}


def wrap(ticks: int) -> int:
    """Into [-HALF, HALF)."""
    return (ticks + HALF) % TICKS_PER_REV - HALF


def deg(ticks: float) -> float:
    return ticks * 360.0 / TICKS_PER_REV


class RangeTracker:
    """Unwraps each joint's position across the 0/4095 boundary and keeps its extremes.

    Assumes no joint moves half a turn between samples (at ~50 Hz that is >9000 deg/s).
    """

    def __init__(self, center: list[int]):
        self.center = list(center)
        self.pos = list(center)
        self.lo = list(center)
        self.hi = list(center)

    def update(self, raw: list[int]) -> None:
        for i, r in enumerate(raw):
            self.pos[i] += wrap(r - self.pos[i])
            self.lo[i] = min(self.lo[i], self.pos[i])
            self.hi[i] = max(self.hi[i], self.pos[i])


def average_position(read: Callable[[], list[int]], samples: int = 10) -> list[int]:
    """Mean of several reads, unwrapped around the first so a pose near 0/4095 averages correctly."""
    first = read()
    sums = [0] * len(first)
    for _ in range(samples):
        for i, r in enumerate(read()):
            sums[i] += wrap(r - first[i])
    return [(f + round(s / samples)) % TICKS_PER_REV for f, s in zip(first, sums, strict=True)]


@dataclass
class Arm:
    bus: FeetechBus
    motors: dict[str, int]

    @property
    def names(self) -> list[str]:
        return list(self.motors)

    @property
    def ids(self) -> list[int]:
        return list(self.motors.values())

    def check_connected(self) -> None:
        missing = [f"{n} (id {i})" for n, i in self.motors.items() if not self.bus.ping(i)]
        if missing:
            raise SystemExit(f"no reply from {', '.join(missing)}; check power, cabling and motor IDs")

    def torque_off(self) -> None:
        for i in self.ids:
            self.bus.write(i, feetech.TORQUE_ENABLE, 0)

    def positions(self) -> list[int]:
        return [self.bus.position(i) for i in self.ids]

    def homing_offsets(self) -> list[int]:
        return [self.bus.homing_offset(i) for i in self.ids]


def record(
    arm: Arm,
    write_servos: bool,
    wait: Callable[[str], None],
    sweep: Callable[[RangeTracker], None],
    direction: Callable[[int], int],
) -> tuple[dict, list[str]]:
    """Run the procedure; return the calibration `[data]` and the joints whose motor turns the other way.

    `wait` blocks for the user; `sweep` streams positions into the tracker until the user is done;
    `direction(i)` returns how far (ticks) joint i's motor turned as the user moved it in its positive
    direction."""
    arm.torque_off()
    if write_servos:
        for i in arm.ids:
            arm.bus.write_eeprom(i, {feetech.HOMING_OFFSET: 0})
    wait("Hold the arm in its zero pose (every joint in the middle of its range), then press Enter.")
    center = average_position(arm.positions)
    if write_servos:
        for i, c in zip(arm.ids, center, strict=True):
            offset = max(c - HALF, -(HALF - 1))  # 11-bit magnitude
            arm.bus.write_eeprom(i, {feetech.HOMING_OFFSET: feetech.to_sign_magnitude(offset, 11)})
        center = average_position(arm.positions)

    tracker = RangeTracker(center)
    sweep(tracker)

    if write_servos:
        for name, i, lo, hi in zip(arm.names, arm.ids, tracker.lo, tracker.hi, strict=True):
            if lo < 0 or hi >= TICKS_PER_REV:  # range crosses the wrap (a full-turn joint): no limits
                lo, hi = 0, TICKS_PER_REV - 1
                print(f"warning: {name} spans the 0/4095 wrap even after centring; position limits left open")
            arm.bus.write_eeprom(i, {feetech.MIN_POSITION_LIMIT: lo, feetech.MAX_POSITION_LIMIT: hi})

    moves = [direction(i) for i in range(len(arm.ids))]
    data = {
        "joints": arm.names,
        "ids": arm.ids,
        "homing_offset": arm.homing_offsets(),
        "center": tracker.center,
        "min": tracker.lo,
        "max": tracker.hi,
        "ticks_per_rev": TICKS_PER_REV,
    }
    return data, [n for n, m in zip(arm.names, moves, strict=True) if m < 0]


def range_table(names: list[str], center: list[int], pos: list[int], lo: list[int], hi: list[int]) -> str:
    rows = [f"{'joint':<15}{'now':>9}{'min':>9}{'max':>9}{'range':>9}{'mid':>8}   (deg from zero pose)"]
    for n, c, p, a, b in zip(names, center, pos, lo, hi, strict=True):
        mid = deg((a + b) / 2 - c)
        rows.append(f"{n:<15}{deg(p - c):>9.1f}{deg(a - c):>9.1f}{deg(b - c):>9.1f}{deg(b - a):>9.1f}{mid:>8.1f}")
    return "\n".join(rows)


def _abbrev(name: str) -> str:
    """shoulder_pan -> sp, gripper -> g: short enough that all joints fit on one status line."""
    return "".join(part[0] for part in name.split("_"))


def _legend(names: list[str]) -> str:
    return ", ".join(f"{_abbrev(n)} = {n}" for n in names)


def _until_enter(prompt: str, status: Callable[[], str], hz: float = 30.0) -> None:
    """Call `status()` at `hz` until the user presses Enter, showing its one line in place (cut to the
    window width so it never wraps, so the prompt above stays on screen). Without a terminal, shows nothing."""
    done = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), done.set()), daemon=True).start()
    print(prompt, flush=True)
    tty = sys.stdout.isatty()
    while not done.is_set():
        line = status()
        if tty:
            width = shutil.get_terminal_size().columns - 1
            sys.stdout.write("\r\x1b[K" + line[:width])  # column 0, clear the line
            sys.stdout.flush()
        time.sleep(1 / hz)
    if tty:
        # Enter echoed a newline after the status line; drop the status so the next prompt follows cleanly.
        sys.stdout.write("\x1b[1A\r\x1b[K")
        sys.stdout.flush()


def _sweep_live(arm: Arm) -> Callable[[RangeTracker], None]:
    def sweep(t: RangeTracker) -> None:
        def status() -> str:
            t.update(arm.positions())
            spans = "  ".join(f"{_abbrev(n)} {deg(b - a):3.0f}" for n, a, b in zip(arm.names, t.lo, t.hi, strict=True))
            return f"range so far (deg): {spans}"

        _until_enter(
            "Move every joint slowly through its full range, firmly to both end stops. Enter when done.\n"
            f"({_legend(arm.names)})",
            status,
        )
        print(range_table(arm.names, t.center, t.pos, t.lo, t.hi))

    return sweep


def _direction_live(arm: Arm) -> Callable[[int], int]:
    def direction(i: int) -> int:
        name = arm.names[i]
        hint = SO101_POSITIVE.get(name, "in its positive direction (see the robot's URDF)")
        while True:
            t = RangeTracker(arm.positions())

            def status(t: RangeTracker = t) -> str:
                t.update(arm.positions())
                return f"  {name}: motor moved {deg(t.pos[i] - t.center[i]):+.1f} deg"

            _until_enter(f"From near the zero pose, move {name} {hint}, by 20 deg or so. Enter when done.", status)
            moved = t.pos[i] - t.center[i]
            if abs(deg(moved)) >= MIN_DIRECTION_MOVE_DEG:
                way = "same as the joint" if moved > 0 else "opposite to the joint (inverted)"
                print(f"  {name}: motor moved {deg(moved):+.1f} deg: {way}")
                return moved
            print(f"  only {deg(moved):+.1f} deg; move it further.")

    return direction


def inverted_line(inverted: list[str]) -> str:
    return "inverted = [" + ", ".join(f'"{n}"' for n in inverted) + "]"


def check(arm: Arm, cal: Calibration, inverted: list[str]) -> None:
    d = cal.data
    if d["joints"] != arm.names:
        raise SystemExit(f"calibration is for joints {d['joints']}, arm has {arm.names}")
    arm.torque_off()

    def status() -> str:
        cells = []
        for n, r, c, a, b in zip(d["joints"], arm.positions(), d["center"], d["min"], d["max"], strict=True):
            s = -1 if n in inverted else 1
            angle, lo, hi = s * deg(wrap(r - c)), *sorted((s * deg(a - c), s * deg(b - c)))
            cells.append(f"{_abbrev(n)} {angle:+6.1f}{'!' if not lo - 2 <= angle <= hi + 2 else ' '}")
        return " ".join(cells)

    _until_enter(
        f"Live joint angles (deg, joint direction) from the {cal.created:%Y-%m-%d %H:%M} calibration; "
        f"! = outside its calibrated range. Enter to stop.\n({_legend(d['joints'])})",
        status,
    )


def find_port(usb_serial: str) -> str:
    from serial.tools import list_ports

    ports = [p.device for p in list_ports.comports() if p.serial_number == usb_serial]
    if not ports:
        raise SystemExit(f"no serial port with USB serial {usb_serial}; is the bus's board plugged in?")
    # macOS lists both /dev/tty.* and /dev/cu.*; cu doesn't wait for carrier detect.
    return min(ports, key=lambda p: "/cu." not in p)


def summarize(data: dict) -> list[str]:
    """Warnings about a recorded calibration."""
    out = []
    for n, c, lo, hi in zip(data["joints"], data["center"], data["min"], data["max"], strict=True):
        if deg(hi - lo) < MIN_EXPECTED_RANGE_DEG:
            out.append(f"{n}: range only {deg(hi - lo):.1f} deg; was it moved end to end?")
        elif n != "gripper" and abs(deg((lo + hi) / 2 - c)) > 0.25 * deg(hi - lo):
            out.append(f"{n}: zero pose is {deg((lo + hi) / 2 - c):+.1f} deg from mid-range; was it centred?")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--setup", required=True, type=Path, help="setup directory, e.g. hardware/setups/so101")
    p.add_argument("--device", default="motor_bus", help="Feetech bus's table in setup.toml (default: motor_bus)")
    p.add_argument("--port", help="serial port (default: found from the device's usb_serial)")
    p.add_argument("--write-servos", action="store_true", help="write homing offsets and position limits")
    p.add_argument("--check", action="store_true", help="show live angles using the saved calibration")
    args = p.parse_args(argv)

    setup = Setup.load(args.setup)
    device = setup.device(args.device)
    if device.get("driver") != DRIVER:
        raise SystemExit(f"[{args.device}] has driver = {device.get('driver')!r}; this calibrates {DRIVER!r} servos")
    motors = device.get("motors", SO101_MOTORS)  # optional `motors = { name = id, … }` in setup.toml
    inverted = device.get("inverted", [])
    if unknown := set(inverted) - set(motors):
        raise SystemExit(f"[{args.device}] inverted names unknown joints {sorted(unknown)}; joints are {list(motors)}")
    port = args.port or find_port(device["usb_serial"])
    path = setup.calibration_path(args.device, KIND)

    arm = Arm(FeetechBus.open(port), dict(motors))
    try:
        arm.check_connected()
        if args.check:
            check(arm, Calibration.load(path, KIND, VERSION), inverted)
            return
        print(f"{len(motors)} servos on {port}; torque off, so support the arm.")
        data, measured_inverted = record(arm, args.write_servos, input, _sweep_live(arm), _direction_live(arm))
    finally:
        arm.bus.close()

    for warning in summarize(data):
        print("warning:", warning)
    if set(measured_inverted) == set(inverted):
        print(f"Joint directions match setup.toml ({inverted_line(inverted)}).")
    else:
        print(f"warning: joint directions differ from setup.toml. In its [{args.device}] table, set")
        print(f"    {inverted_line(measured_inverted)}")
    if input(f"Save to {path}? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        print("Not saved." + (" Servo EEPROM was already written." if args.write_servos else ""))
        return
    method = "hand sweep" + (", servo homing and limits written" if args.write_servos else "")
    span = [math.radians(deg(b - a)) for a, b in zip(data["min"], data["max"], strict=True)]
    quality = {"min_range_rad": round(min(span), 4)}
    Calibration(KIND, VERSION, args.device, data, serial=device.get("usb_serial"), method=method, quality=quality).save(
        path
    )
    print(f"Saved {path}")
