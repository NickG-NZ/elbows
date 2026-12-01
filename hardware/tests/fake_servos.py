"""A simulated Feetech servo bus for the hardware tests."""

from __future__ import annotations

from hardware import feetech


class FakeServos:
    """Simulated STS3215s behind a serial port: register memory, Homing_Offset, the EEPROM lock, sync writes,
    and (with `follow`) servos that reach their goal at once while torque is on, unless listed in `stuck`."""

    def __init__(self, actual: dict[int, int]):
        self.actual = dict(actual)  # true encoder reading per motor ID, 0..4095
        self.mem = {m: {} for m in actual}
        self.eeprom_writes: list[tuple[int, int]] = []
        self.out = b""
        self.follow = False
        self.stuck: set[int] = set()
        # A stale internal target, as real STS3215s had after calibrating: a goal written with torque on moves
        # the servo `stale_step` ticks towards it instead of to the goal.
        self.stale: dict[int, int] = {}
        self.stale_step = 10
        self.log: list[tuple[str, int, int, int]] = []  # (instr, motor, address, value) of every write

    def reg(self, motor: int, address: int, size: int = 2) -> int:
        return int.from_bytes(bytes(self.mem[motor].get(address + k, 0) for k in range(size)), "little")

    def _store(self, kind: str, motor: int, address: int, data: bytes) -> None:
        for k, b in enumerate(data):
            self.mem[motor][address + k] = b
        self.log.append((kind, motor, address, int.from_bytes(data, "little")))
        if address == 42 and self.reg(motor, 40, 1) and motor in self.stale:
            d = self.stale[motor] - self.actual[motor]
            self.actual[motor] += max(-self.stale_step, min(self.stale_step, d))
        elif self.follow and address == 42 and self.reg(motor, 40, 1) and motor not in self.stuck:
            offset = feetech.from_sign_magnitude(self.reg(motor, 31), 11)
            self.actual[motor] = (int.from_bytes(data, "little") + offset) % feetech.TICKS_PER_REV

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
        if motor == feetech.BROADCAST and instr == feetech.SYNC_WRITE:
            address, size, rest = params[0], params[1], params[2:]
            for k in range(0, len(rest), size + 1):
                if rest[k] in self.mem:
                    self._store("sync", rest[k], address, rest[k + 1 : k + 1 + size])
            return len(data)  # no reply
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
            self._store("write", motor, address, params[1:])
            if address < 40:
                self.eeprom_writes.append((motor, address))
        body = bytes([motor, len(reply) + 2, 0]) + reply
        self.out = b"\xff\xff" + body + bytes([feetech.checksum(body)])
        return len(data)
