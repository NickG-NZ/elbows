"""SO-101 calibration, by hand: joint centring, ranges, direction and alignment with the sim.

With torque off you move every joint through its full range, end stop to end stop, while positions
stream; each joint's zero is the midpoint of its range. Then you move each joint a little in its positive
direction, which records whether its motor turns the same way as the joint.

    uv run so101-calibrate --setup hardware/setups/so101                 # record, then save
    uv run so101-calibrate --setup hardware/setups/so101 --write-servos  # also centre the servos
    uv run so101-calibrate --setup hardware/setups/so101 --check         # live angles from the saved file
    uv run so101-calibrate --setup hardware/setups/so101 --align         # redo sim_center, no arm needed
    uv run so101-calibrate --setup hardware/setups/so101 --correct elbow_flex=3.9  # a measured zero error

`--write-servos` centres each servo: it writes Homing_Offset to EEPROM so the midpoint of the joint's range
reads 2048 (half a turn from the 0/4095 wrap, so no range under 360 deg crosses it), then writes the range
as the servo's position limits. Without it nothing is written to the servos. Position targets are plain
0..4095 values, so a range that crosses the wrap would make the servo turn the long way, through its end
stop; centring prevents that.

Saved as kind `joint_ranges`, version 3, at `<setup>/calibration/<device>_calib.toml`. `[data]`:

    joints, ids        joint names and servo IDs, in order
    homing_offset      the servo's Homing_Offset register when calibrated
    center             Present_Position at the midpoint of the range (the joint's zero)
    min, max           Present_Position extremes, unwrapped around `center` (outside 0..4095 if the range
                       crosses the wrap, which only happens without --write-servos)
    direction          +1 if the motor turns the same way as the joint's positive direction (the URDF's),
                       -1 if opposite
    sim_center         Present_Position at the sim's zero (the URDF's q = 0)
    sim_aligned        whether sim_center came from the joint's CAD end stops; if not, sim_center = center
    sim_correction     measured zero error (deg) on top of that, e.g. from an inclinometer: how much the joint
                       read too high. sim_center includes it
    ticks_per_rev      4096

All positions are motor ticks. Joint angle (rad), matching the sim = direction * wrap(position - sim_center)
* 2π / ticks_per_rev, with wrap into [-ticks/2, ticks/2).

sim_center assumes the real range's midpoint is the CAD range's midpoint: with the CAD end stops at
`lower`..`upper` deg in sim coordinates (`--sim-stops`, the robot's hard_stops.toml), the real midpoint
`center` is at sim angle b = (lower + upper) / 2, so sim_center = center - direction * b (in ticks). A
joint with only one CAD stop (the other side's contact isn't its own) puts that real stop at the CAD one
instead. This corrects where the URDF's zero sits in the joint's range; it can't see CAD-vs-reality errors
that move one end stop and not the other. `--correct joint=deg` adds a measured error to
sim_correction (deg = reading minus true angle); `--align` keeps it. Version 1 had no `direction`, version 2
no `sim_center`, version 3 no `sim_correction`.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import threading
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .. import feetech
from ..calibration import Calibration, CalibrationError
from ..feetech import TICKS_PER_REV, FeetechBus
from ..setup import Setup

# The stock SO-101's CAD end stops, in sim joint coordinates (degrees). Read as a file: hardware doesn't
# depend on elbows_sim.
SO101_SIM_STOPS = Path(__file__).parents[4] / "elbows_sim/src/elbows_sim/robots/so101/hard_stops.toml"

KIND, VERSION = "joint_ranges", 4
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
POWER_CYCLE = (
    "Power-cycle the servos now (unplug their 12 V supply for a few seconds) before driving them: after "
    "--write-servos they can keep chasing stale internal targets, ignoring new goals, until restarted."
)
MIN_DIRECTION_MOVE_DEG = 10.0
# Positive direction of each SO-101 joint (so101_new_calib.urdf), described from its zero pose: upper arm
# vertical, forearm pointing forward.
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
    sweep: Callable[[RangeTracker], None],
    direction: Callable[[int], int],
) -> dict:
    """Run the procedure and return the calibration `[data]`.

    `sweep` streams positions into the tracker until the user is done; `direction(i)` returns how far
    (ticks) joint i's motor turned as the user moved it in its positive direction."""
    arm.torque_off()
    if write_servos:
        for i in arm.ids:
            arm.bus.write_eeprom(i, {feetech.HOMING_OFFSET: 0})
    tracker = RangeTracker(average_position(arm.positions))
    sweep(tracker)

    center, lo, hi = [], [], []
    for name, i, a, b in zip(arm.names, arm.ids, tracker.lo, tracker.hi, strict=True):
        mid = (a + b) // 2  # unwrapped; the servo reads it as mid % TICKS_PER_REV
        offset = max(mid % TICKS_PER_REV - HALF, -(HALF - 1)) if write_servos else 0  # 11-bit magnitude
        c = mid % TICKS_PER_REV - offset  # what the servo reads at the midpoint once `offset` is written
        center.append(c)
        lo.append(c + a - mid)
        hi.append(c + b - mid)
        if write_servos:
            arm.bus.write_eeprom(i, {feetech.HOMING_OFFSET: feetech.to_sign_magnitude(offset, 11)})
            limits = (lo[-1], hi[-1])
            if lo[-1] < 0 or hi[-1] >= TICKS_PER_REV:  # a range of a full turn: can't be kept off the wrap
                limits = (0, TICKS_PER_REV - 1)
                print(f"warning: {name}'s range is a full turn; position limits left open")
            arm.bus.write_eeprom(i, {feetech.MIN_POSITION_LIMIT: limits[0], feetech.MAX_POSITION_LIMIT: limits[1]})

    moves = [direction(i) for i in range(len(arm.ids))]
    return {
        "joints": arm.names,
        "ids": arm.ids,
        "homing_offset": arm.homing_offsets(),
        "center": center,
        "min": lo,
        "max": hi,
        "direction": [1 if m > 0 else -1 for m in moves],
        "ticks_per_rev": TICKS_PER_REV,
    }


Stops = dict[str, tuple[float | None, float | None]]


def load_sim_stops(path: Path) -> Stops:
    """Joint -> (lower, upper) CAD end stops in sim degrees, from a hard_stops.toml. A joint may have only one:
    the other side's stop isn't the joint's own (another part collides first)."""
    with path.open("rb") as f:
        tables = tomllib.load(f)
    return {
        j: (t.get("lower"), t.get("upper"))
        for j, t in tables.items()
        if isinstance(t, dict) and ("lower" in t or "upper" in t)
    }


def _ticks(degrees: float) -> int:
    return round(degrees * TICKS_PER_REV / 360)


def align(data: dict, stops: Stops) -> dict:
    """`data` with sim_center and sim_aligned set from the CAD end stops (see the module docstring).

    With both stops, the real range's midpoint is put at the CAD midpoint. With one, that real end stop is
    put at the CAD one: sim angle q at tick t is direction * (t - sim_center), and the real tick at the sim's
    lower stop is `min` if direction is +1, else `max`."""
    sim_center, aligned = [], []
    for n, c, lo, hi, s in zip(
        data["joints"], data["center"], data["min"], data["max"], data["direction"], strict=True
    ):
        cl, cu = stops.get(n, (None, None))
        if cl is not None and cu is not None:
            sim_center.append(c - s * _ticks((cl + cu) / 2))
        elif cl is not None:
            sim_center.append((lo if s > 0 else hi) - s * _ticks(cl))
        elif cu is not None:
            sim_center.append((hi if s > 0 else lo) - s * _ticks(cu))
        else:
            sim_center.append(c)
        aligned.append(cl is not None or cu is not None)
    # A joint that reads `e` too high has its zero `e` further along: q = direction * (t - sim_center).
    correction = data.get("sim_correction", [0.0] * len(sim_center))
    sim_center = [sc + s * _ticks(e) for sc, s, e in zip(sim_center, data["direction"], correction, strict=True)]
    return {**data, "sim_center": sim_center, "sim_aligned": aligned, "sim_correction": correction}


def alignment_table(data: dict, stops: Stops) -> str:
    """Each joint's real range in sim coordinates next to its CAD range."""
    rows = [
        f"{'joint':<15}{'real range':>17}{'stop range':>17}{'width diff':>12}{'sim at mid':>12}{'measured':>10}   (deg)"
    ]
    correction = data.get("sim_correction", [0.0] * len(data["joints"]))
    for n, c, sc, a, b, s, e in zip(
        data["joints"],
        data["center"],
        data["sim_center"],
        data["min"],
        data["max"],
        data["direction"],
        correction,
        strict=True,
    ):
        lo, hi = sorted((s * deg(a - sc), s * deg(b - sc)))
        real = f"{lo:+.1f} .. {hi:+.1f}"
        measured = f"{e:+10.1f}" if e else ""
        if n not in stops:
            rows.append(f"{n:<15}{real:>17}   no CAD stops: sim zero = range midpoint{measured}")
            continue
        cl, cu = stops[n]
        cad = f"{'?' if cl is None else f'{cl:+.1f}'} .. {'?' if cu is None else f'{cu:+.1f}'}"
        width = f"{(hi - lo) - (cu - cl):+.1f}" if cl is not None and cu is not None else "one stop"
        rows.append(f"{n:<15}{real:>17}{cad:>17}{width:>12}{s * deg(c - sc):>+12.1f}{measured}")
    return "\n".join(rows)


def range_table(data: dict) -> str:
    rows = [
        f"{'':15}{'deg, from midpoint':>24}  {'ticks':>12}",
        f"{'joint':<15}{'range':>8}{'min':>8}{'max':>8}  {'min':>6}{'max':>6}  direction",
    ]
    rows += [
        f"{n:<15}{deg(b - a):>8.1f}{deg(a - c):>8.1f}{deg(b - c):>8.1f}  {a:>6}{b:>6}  {s:+d}"
        for n, c, a, b, s in zip(
            data["joints"], data["center"], data["min"], data["max"], data["direction"], strict=True
        )
    ]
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

            _until_enter(f"From mid-range, move {name} {hint}, by 20 deg or so. Enter when done.", status)
            moved = t.pos[i] - t.center[i]
            if abs(deg(moved)) >= MIN_DIRECTION_MOVE_DEG:
                way = "same as the joint (direction +1)" if moved > 0 else "opposite to the joint (direction -1)"
                print(f"  {name}: motor moved {deg(moved):+.1f} deg: {way}")
                return moved
            print(f"  only {deg(moved):+.1f} deg; move it further.")

    return direction


def check(arm: Arm, cal: Calibration) -> None:
    d = cal.data
    if d["joints"] != arm.names:
        raise SystemExit(f"calibration is for joints {d['joints']}, arm has {arm.names}")
    arm.torque_off()

    def status() -> str:
        cells = []
        rows = zip(d["joints"], arm.positions(), d["sim_center"], d["min"], d["max"], d["direction"], strict=True)
        for n, r, c, a, b, s in rows:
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
    for n, lo, hi in zip(data["joints"], data["min"], data["max"], strict=True):
        if deg(hi - lo) < MIN_EXPECTED_RANGE_DEG:
            out.append(f"{n}: range only {deg(hi - lo):.1f} deg; was it moved end to end?")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--setup", required=True, type=Path, help="setup directory, e.g. hardware/setups/so101")
    p.add_argument("--device", default="motor_bus", help="Feetech bus's table in setup.toml (default: motor_bus)")
    p.add_argument("--port", help="serial port (default: found from the device's usb_serial)")
    p.add_argument("--write-servos", action="store_true", help="write homing offsets and position limits")
    p.add_argument("--check", action="store_true", help="show live angles using the saved calibration")
    p.add_argument("--align", action="store_true", help="recompute the saved calibration's sim_center (no arm needed)")
    p.add_argument("--sim-stops", type=Path, default=SO101_SIM_STOPS, help="CAD end stops (default: stock SO-101's)")
    p.add_argument(
        "--correct",
        nargs="+",
        metavar="JOINT=DEG",
        help="add measured zero errors (reading minus true angle, deg) to the saved calibration (no arm needed)",
    )
    args = p.parse_args(argv)
    stops = load_sim_stops(args.sim_stops) if args.sim_stops.is_file() else {}
    if not stops:
        print(f"warning: no CAD end stops in {args.sim_stops}; sim_center = center for every joint")

    setup = Setup.load(args.setup)
    device = setup.device(args.device)
    if device.get("driver") != DRIVER:
        raise SystemExit(f"[{args.device}] has driver = {device.get('driver')!r}; this calibrates {DRIVER!r} servos")
    motors = device.get("motors", SO101_MOTORS)  # optional `motors = { name = id, … }` in setup.toml
    path = setup.calibration_path(args.device)
    if args.align or args.correct:
        _realign(path, stops, args.sim_stops, _parse_corrections(args.correct or []))
        return
    port = args.port or find_port(device["usb_serial"])

    arm = Arm(FeetechBus.open(port), dict(motors))
    try:
        arm.check_connected()
        if args.check:
            check(arm, Calibration.load(path, KIND, VERSION))
            return
        print(f"{len(motors)} servos on {port}; torque off, so support the arm.")
        data = align(record(arm, args.write_servos, _sweep_live(arm), _direction_live(arm)), stops)
    finally:
        arm.bus.close()

    print(range_table(data))
    print(alignment_table(data, stops))
    for warning in summarize(data):
        print("warning:", warning)
    if input(f"Save to {path}? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        print("Not saved." + (" Servo EEPROM was already written." if args.write_servos else ""))
        if args.write_servos:
            print(POWER_CYCLE)
        return
    method = "hand sweep" + (", servo homing and limits written" if args.write_servos else "")
    method += f"; sim_center from {_short(args.sim_stops)}" if stops else ""
    span = [math.radians(deg(b - a)) for a, b in zip(data["min"], data["max"], strict=True)]
    quality = {"min_range_rad": round(min(span), 4)}
    Calibration(KIND, VERSION, args.device, data, serial=device.get("usb_serial"), method=method, quality=quality).save(
        path
    )
    print(f"Saved {path}")
    if args.write_servos:
        print(POWER_CYCLE)


def _short(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def _parse_corrections(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        joint, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--correct takes JOINT=DEG, got {item!r}")
        out[joint] = float(value)
    return out


def _realign(path: Path, stops: Stops, stops_path: Path, corrections: dict[str, float] | None = None) -> None:
    """Recompute sim_center in a saved calibration (version 2 to 4) from `stops`, after adding `corrections`
    (joint -> deg) to its sim_correction, and save it as the current version."""
    for version in (VERSION, 3, 2):
        try:
            cal = Calibration.load(path, KIND, version)
            break
        except CalibrationError:
            if version == 2:
                raise
    joints = cal.data["joints"]
    if unknown := set(corrections or {}) - set(joints):
        raise SystemExit(f"--correct: unknown joints {sorted(unknown)}; joints are {joints}")
    correction = list(cal.data.get("sim_correction", [0.0] * len(joints)))
    for j, e in (corrections or {}).items():
        correction[joints.index(j)] = round(correction[joints.index(j)] + e, 2)
    cal.data = align({**cal.data, "sim_correction": correction}, stops)
    print(alignment_table(cal.data, stops))
    cal.version = VERSION
    cal.method = cal.method.split("; sim_center")[0] + (f"; sim_center from {_short(stops_path)}" if stops else "")
    cal.save(path)
    print(f"Saved {path}")
