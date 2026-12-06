"""Robot setups: one directory per physical rig, e.g. `hardware/setups/so101/` (its `setup.toml` is
committed; calibration stays local; template `hardware/setups/example/`). Mirrors `rt-devices`' `setup` module.

    hardware/setups/<setup>/
      setup.toml                         devices on this rig, one [devices.<name>] table each; tools' settings
      calibration/<device>_calib.toml    this rig's in-situ calibration of each device
    hardware/devices/<serial>_calib.toml  per-unit characterization, follows the hardware
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

SETUP_FILE = "setup.toml"


@dataclass(frozen=True)
class Setup:
    dir: Path
    devices: dict[str, dict]

    @classmethod
    def load(cls, path: str | Path) -> Setup:
        """Load a setup from its directory (or its `setup.toml`)."""
        path = Path(path).expanduser()
        file = path / SETUP_FILE if path.is_dir() else path
        if not file.is_file():
            raise FileNotFoundError(f"no setup file {file}; copy hardware/setups/example/ and fill it in")
        with file.open("rb") as f:
            tables = tomllib.load(f)
        for name, value in tables.items():
            if not isinstance(value, dict):
                raise TypeError(f"{file}: top-level key {name!r} must be a [table]")
            # The layout before [devices]: a device table at the top level.
            if name != "devices" and "driver" in value:
                raise TypeError(f"{file}: [{name}] looks like a device; device tables are now [devices.{name}]")
        devices = tables.get("devices", {})
        for name, value in devices.items():
            if not isinstance(value, dict):
                raise TypeError(f"{file}: devices.{name} must be a [devices.{name}] table")
        return cls(file.parent, devices)

    def device(self, name: str) -> dict:
        if name not in self.devices:
            raise KeyError(f"no [devices.{name}] in {self.dir / SETUP_FILE}; have {sorted(self.devices)}")
        return self.devices[name]

    def calibration_path(self, device: str) -> Path:
        """Where this rig's in-situ calibration of `device` (its table name) lives (may not exist yet)."""
        return self.dir / "calibration" / f"{device}_calib.toml"

    def characterization_path(self, serial: str) -> Path:
        """Where the characterization of the unit with this serial lives (may not exist yet)."""
        return self.dir.parent.parent / "devices" / f"{serial}_calib.toml"
