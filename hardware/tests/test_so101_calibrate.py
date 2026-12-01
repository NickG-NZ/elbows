from __future__ import annotations

import pytest
from hardware.feetech import FeetechBus, FeetechError
from hardware.joint_ranges import Arm, RangeTracker, average_position, record, summarize, wrap

from hardware import feetech, joint_ranges


class FakeServos:
    """Simulated STS3215s behind a serial port: register memory, Homing_Offset and the EEPROM lock."""

    def __init__(self, actual: dict[int, int]):
        self.actual = dict(actual)  # true encoder reading per motor ID, 0..4095
        self.mem = {m: {} for m in actual}
        self.eeprom_writes: list[tuple[int, int]] = []
        self.out = b""

    def present(self, motor: int) -> int:
        offset = feetech.from_sign_magnitude(self.mem[motor].get(31, 0) | self.mem[motor].get(32, 0) << 8, 11)
        return (self.actual[motor] - offset) % feetech.TICKS_PER_REV

    def reset_input_buffer(self) -> None:
        self.out = b""

    def read(self, size: int) -> bytes:
        chunk, self.out = self.out[:size], self.out[size:]
        return chunk

    def write(self, data: bytes) -> int:
        assert data[:2] == b"\xff\xff" and feetech.checksum(data[2:-1]) == data[-1]
        motor, instr, params = data[2], data[4], data[5:-1]
        if motor not in self.mem:
            return len(data)  # nobody answers
        reply = b""
        if instr == feetech.READ:
            address, size = params
            if address == 56:
                reply = self.present(motor).to_bytes(2, "little")
            else:
                reply = bytes(self.mem[motor].get(address + k, 0) for k in range(size))
        elif instr == feetech.WRITE:
            address = params[0]
            if address < 40 and self.mem[motor].get(55, 1):
                raise AssertionError("EEPROM written while locked")
            for k, b in enumerate(params[1:]):
                self.mem[motor][address + k] = b
            if address < 40:
                self.eeprom_writes.append((motor, address))
        body = bytes([motor, len(reply) + 2, 0]) + reply
        self.out = b"\xff\xff" + body + bytes([feetech.checksum(body)])
        return len(data)


def test_packet_and_sign_magnitude():
    assert feetech.packet(1, feetech.READ, bytes([56, 2])) == bytes([0xFF, 0xFF, 1, 4, 2, 56, 2, 0xBE])
    for v in (0, 5, -5, 2047, -2047):
        assert feetech.from_sign_magnitude(feetech.to_sign_magnitude(v, 11), 11) == v
    with pytest.raises(ValueError):
        feetech.to_sign_magnitude(2048, 11)


def test_bus_reads_writes_and_reports_missing_motor():
    servos = FakeServos({1: 1234})
    bus = FeetechBus(servos)
    assert bus.position(1) == 1234
    assert bus.ping(1) and not bus.ping(2)
    with pytest.raises(FeetechError, match="no reply"):
        bus.position(2)


def test_tracker_unwraps_across_zero():
    t = RangeTracker([4000])
    for raw in [4050, 10, 150, 4090, 3800]:  # +50, +106 (wrapped), +246, then back below center
        t.update([raw])
    assert (t.lo[0], t.hi[0], t.pos[0]) == (3800, 4096 + 150, 3800)
    assert wrap(4095) == -1 and wrap(-2049) == 2047


def test_average_near_wrap():
    reads = iter([[4094], [4095], [1], [4095], [1], [4095], [1], [4095], [1], [4095], [1]])
    assert average_position(lambda: next(reads)) in ([0], [4095])


def _sweep(servos: FakeServos, moves: dict[int, list[int]]):
    """A sweep that moves each motor through `moves` (deltas from where it is), feeding the tracker."""

    def sweep(t: RangeTracker):
        start = dict(servos.actual)
        ids = list(servos.actual)
        for m, deltas in moves.items():
            for d in deltas:
                servos.actual[m] = (start[m] + d) % 4096
                t.update([servos.present(i) for i in ids])
            servos.actual[m] = start[m]

    return sweep


def test_record_without_writing_servos():
    servos = FakeServos({1: 100, 2: 3000})  # motor 1's range crosses the wrap
    arm = Arm(FeetechBus(servos), {"a": 1, "b": 2})
    sweep = _sweep(servos, {1: [-600, 700], 2: [-1000, 900]})
    data = record(arm, False, sweep, [200, -150].__getitem__)
    assert data["direction"] == [1, -1]
    assert data["center"] == [150, 2950]  # range midpoints
    assert (data["min"], data["max"]) == ([-500, 2000], [800, 3900])
    assert data["homing_offset"] == [0, 0]
    assert servos.eeprom_writes == []
    assert summarize(data) == []


def test_record_writing_servos_centres_the_range_midpoint():
    servos = FakeServos({1: 100, 2: 3000})
    arm = Arm(FeetechBus(servos), {"a": 1, "b": 2})
    data = record(arm, True, _sweep(servos, {1: [-600, 700], 2: [-1000, 900]}), [200, 150].__getitem__)
    assert data["direction"] == [1, 1]
    assert data["center"] == [2048, 2048]
    assert data["homing_offset"] == [150 - 2048, 2950 - 2048]
    assert (data["min"], data["max"]) == ([1398, 1098], [2698, 2998])
    servos.actual[1] = 150
    assert servos.present(1) == 2048
    for m, lo, hi in [(1, 1398, 2698), (2, 1098, 2998)]:
        mem = servos.mem[m]
        assert (mem[9] | mem[10] << 8, mem[11] | mem[12] << 8) == (lo, hi)
        assert mem[55] == 1  # relocked


def test_wrist_roll_started_off_centre_ends_up_off_the_wrap():
    # The first real run: wrist_roll's 336 deg range ran 1130..4955 ticks from where it was held, across
    # the wrap. Centring on the midpoint brings it inside 0..4095, so limits can be written.
    servos = FakeServos({5: 3000})
    arm = Arm(FeetechBus(servos), {"wrist_roll": 5})
    data = record(arm, True, _sweep(servos, {5: [1130 - 3000, 0, 4955 - 3000]}), [100].__getitem__)
    assert (data["center"], data["min"], data["max"]) == ([2048], [136], [3961])
    mem = servos.mem[5]
    assert (mem[9] | mem[10] << 8, mem[11] | mem[12] << 8) == (136, 3961)


def test_summarize_flags_unmoved_joints():
    data = {"joints": ["a", "b"], "center": [2048, 2048], "min": [2040, 1048], "max": [2050, 3048]}
    warnings = summarize(data)
    assert len(warnings) == 1 and "a: range only" in warnings[0]


def test_refuses_a_device_that_is_not_a_feetech_bus(tmp_path):
    (tmp_path / "setup.toml").write_text('[motor_bus]\ndriver = "can"\ninterface = "can0"\n')
    with pytest.raises(SystemExit, match="feetech"):
        joint_ranges.main(["--setup", str(tmp_path)])


def test_align_puts_the_cad_midpoint_at_the_real_midpoint(tmp_path):
    stops_file = tmp_path / "hard_stops.toml"
    stops_file.write_text('[wrist_roll]\nlower = -163.4\nupper = 170.4\nsource = "CAD"\n[elbow_flex]\nlower = -90.0\n')
    stops = joint_ranges.load_sim_stops(stops_file)
    assert stops == {"wrist_roll": (-163.4, 170.4), "elbow_flex": (-90.0, None)}
    data = {
        "joints": ["wrist_roll", "wrist_roll_flipped", "elbow_flex"],
        "center": [2048, 2048, 2048],
        "min": [121, 121, 939],
        "max": [3975, 3975, 3158],
        "direction": [1, -1, 1],
    }
    stops["wrist_roll_flipped"] = stops["wrist_roll"]
    del stops["elbow_flex"]
    out = joint_ranges.align(data, stops)
    # CAD midpoint +3.5 deg = 40 ticks: the real midpoint (2048) must read +3.5 deg in sim coordinates.
    assert out["sim_center"] == [2008, 2088, 2048]
    assert out["sim_aligned"] == [True, True, False]
    for sc, s in zip(out["sim_center"][:2], [1, -1], strict=True):
        assert s * joint_ranges.deg(2048 - sc) == pytest.approx(3.5, abs=0.1)
    assert "no CAD stops" in joint_ranges.alignment_table(out, stops)


def test_realign_upgrades_a_version_2_file(tmp_path):
    from hardware import Calibration

    data = {"joints": ["g"], "ids": [6], "homing_offset": [0], "center": [2048], "min": [1303], "max": [2794]}
    data |= {"direction": [1], "ticks_per_rev": 4096}
    path = Calibration("joint_ranges", 2, "motor_bus", data, method="hand sweep").save(tmp_path / "jr.toml")
    stops = tmp_path / "hard_stops.toml"
    stops.write_text("[g]\nlower = -11.4\nupper = 113.1\n")
    joint_ranges._realign(path, joint_ranges.load_sim_stops(stops), stops)
    cal = Calibration.load(path, "joint_ranges", joint_ranges.VERSION)
    assert joint_ranges.VERSION == 4 and cal.data["sim_center"] == [2048 - 579] and cal.data["sim_aligned"] == [True]
    assert cal.method.startswith("hand sweep; sim_center from ")


def test_align_with_one_stop_puts_that_real_stop_at_the_cad_one():
    data = {"joints": ["e", "e_flipped"], "center": [2048, 2048], "min": [939, 939], "max": [3158, 3158]}
    data["direction"] = [1, -1]
    stops = {"e": (-96.9, None), "e_flipped": (-96.9, None)}
    out = joint_ranges.align(data, stops)
    for t, sc, s in zip([939, 3158], out["sim_center"], [1, -1], strict=True):  # the real tick at the sim's lower
        assert s * joint_ranges.deg(t - sc) == pytest.approx(-96.9, abs=0.1)
    assert out["sim_aligned"] == [True, True]
    assert "one stop" in joint_ranges.alignment_table(out, stops)


def test_measured_corrections_add_up_and_survive_realign(tmp_path):
    from hardware import Calibration

    data = {"joints": ["e", "w"], "ids": [3, 4], "homing_offset": [0, 0], "center": [2048, 2048]}
    data |= {"min": [939, 879], "max": [3158, 3217], "direction": [1, -1], "ticks_per_rev": 4096}
    path = Calibration("joint_ranges", 3, "motor_bus", data, method="hand sweep").save(tmp_path / "jr.toml")
    stops = tmp_path / "missing.toml"
    joint_ranges._realign(path, {}, stops, {"e": 3.9, "w": -1.6})
    joint_ranges._realign(path, {}, stops, {"e": 0.1})
    joint_ranges._realign(path, {}, stops)  # --align alone keeps the corrections
    d = Calibration.load(path, "joint_ranges", 4).data
    assert d["sim_correction"] == [4.0, -1.6]
    for t, sc, s, e in zip([2048, 2048], d["sim_center"], [1, -1], [4.0, -1.6], strict=True):
        # The tick that used to read e now reads 0 (to within a tick).
        assert s * joint_ranges.deg(t + s * joint_ranges._ticks(e) - sc) == pytest.approx(0, abs=0.1)
    with pytest.raises(SystemExit, match="unknown joints"):
        joint_ranges._realign(path, {}, stops, {"x": 1.0})
