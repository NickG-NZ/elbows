"""Minimal Feetech STS (STS3215) servo bus client, for calibration procedures run with `robotd` stopped.

Half-duplex serial, 1 Mbaud. Packets are `FF FF id len instr params… checksum`; replies are
`FF FF id len error params… checksum`, with checksum = ~(id + len + …) & 0xFF and STS values little-endian.
The real-time driver will live in Rust (`rt-devices`); this only covers what calibration needs.
"""

from __future__ import annotations

from typing import Protocol

TICKS_PER_REV = 4096

# STS3215 control table: (address, size in bytes).
MIN_POSITION_LIMIT = (9, 2)
MAX_POSITION_LIMIT = (11, 2)
HOMING_OFFSET = (31, 2)  # sign-magnitude, sign bit 11; Present_Position = actual - offset
TORQUE_ENABLE = (40, 1)
ACCELERATION = (41, 1)  # 100 ticks/s^2 per unit; 0 = no limit
GOAL_POSITION = (42, 2)
GOAL_SPEED = (46, 2)  # ticks/s; in position mode, the speed limit towards the goal (0 = no limit)
TORQUE_LIMIT = (48, 2)  # 0.1 % of rated torque, 0..1000 (RAM; the EEPROM default is at 16)
LOCK = (55, 1)  # 0 lets EEPROM writes persist; set back to 1 afterwards
PRESENT_POSITION = (56, 2)  # sign-magnitude, sign bit 15

PING, READ, WRITE, SYNC_WRITE = 0x01, 0x02, 0x03, 0x83
BROADCAST = 0xFE


class FeetechError(IOError):
    pass


class Transport(Protocol):
    """What we need from a `serial.Serial` (tests substitute a fake)."""

    def write(self, data: bytes) -> int | None: ...
    def read(self, size: int) -> bytes: ...
    def reset_input_buffer(self) -> None: ...


def checksum(body: bytes) -> int:
    return ~sum(body) & 0xFF


def packet(motor: int, instr: int, params: bytes = b"") -> bytes:
    body = bytes([motor, len(params) + 2, instr]) + params
    return b"\xff\xff" + body + bytes([checksum(body)])


def to_sign_magnitude(value: int, sign_bit: int) -> int:
    if abs(value) >= 1 << sign_bit:
        raise ValueError(f"{value} does not fit in {sign_bit} magnitude bits")
    return abs(value) | ((1 << sign_bit) if value < 0 else 0)


def from_sign_magnitude(raw: int, sign_bit: int) -> int:
    magnitude = raw & ((1 << sign_bit) - 1)
    return -magnitude if raw & (1 << sign_bit) else magnitude


class FeetechBus:
    def __init__(self, transport: Transport):
        self.io = transport

    @classmethod
    def open(cls, port: str, baudrate: int = 1_000_000) -> FeetechBus:
        import serial

        return cls(serial.Serial(port, baudrate, timeout=0.05))

    def close(self) -> None:
        close = getattr(self.io, "close", None)
        if close:
            close()

    def _exchange(self, motor: int, instr: int, params: bytes = b"") -> bytes:
        self.io.reset_input_buffer()
        self.io.write(packet(motor, instr, params))
        head = self.io.read(4)
        if len(head) < 4 or head[:2] != b"\xff\xff":
            raise FeetechError(f"motor {motor}: no reply (wrong ID, baud rate, or no power?)")
        if head[2] != motor:
            raise FeetechError(f"motor {motor}: reply from motor {head[2]}")
        rest = self.io.read(head[3])
        if len(rest) < head[3]:
            raise FeetechError(f"motor {motor}: truncated reply")
        if checksum(head[2:] + rest[:-1]) != rest[-1]:
            raise FeetechError(f"motor {motor}: bad checksum")
        error, params = rest[0], rest[1:-1]
        if error:
            raise FeetechError(f"motor {motor}: status error 0x{error:02x} (voltage, angle, overheat or overload)")
        return params

    def ping(self, motor: int) -> bool:
        try:
            self._exchange(motor, PING)
        except FeetechError:
            return False
        return True

    def read(self, motor: int, register: tuple[int, int]) -> int:
        address, size = register
        return int.from_bytes(self._exchange(motor, READ, bytes([address, size])), "little")

    def write(self, motor: int, register: tuple[int, int], value: int) -> None:
        address, size = register
        self._exchange(motor, WRITE, bytes([address]) + value.to_bytes(size, "little"))

    def sync_write(self, register: tuple[int, int], values: dict[int, int]) -> None:
        """Write one register on several motors in a single packet (no reply)."""
        address, size = register
        params = bytes([address, size])
        for motor, value in values.items():
            params += bytes([motor]) + value.to_bytes(size, "little")
        self.io.write(packet(BROADCAST, SYNC_WRITE, params))

    def position(self, motor: int) -> int:
        return from_sign_magnitude(self.read(motor, PRESENT_POSITION), 15)

    def homing_offset(self, motor: int) -> int:
        return from_sign_magnitude(self.read(motor, HOMING_OFFSET), 11)

    def write_eeprom(self, motor: int, values: dict[tuple[int, int], int]) -> None:
        """Write EEPROM registers so they persist across power cycles (torque must be off)."""
        self.write(motor, LOCK, 0)
        try:
            for register, value in values.items():
                self.write(motor, register, value)
        finally:
            self.write(motor, LOCK, 1)
