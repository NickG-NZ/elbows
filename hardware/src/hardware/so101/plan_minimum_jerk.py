"""Generate a minimum-jerk SO-101 trajectory. Feedforward assumes a second-order position response for each servo."""

import argparse
import tomllib
from pathlib import Path

import numpy as np
from elbows_sim.core.trajectory import JointTrajectory, minimum_jerk_feedforward
from elbows_sim.formats.actuators import load_actuators
from elbows_sim.robots.so101 import HERE


def so101_feedforward(
    joints: list[str], start: np.ndarray, end: np.ndarray, duration: float, samples: int
) -> JointTrajectory:
    """Use the fitted response in the rig's joint order, with positions in radians."""
    servos = load_actuators(HERE / "actuators_robotd.toml", joints)
    return minimum_jerk_feedforward(
        start,
        end,
        duration=duration,
        samples=samples,
        response_frequency=[servos[j].response_frequency for j in joints],
        response_damping=[servos[j].response_damping for j in joints],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=Path("hardware/setups/so101"))
    parser.add_argument("--start-deg", nargs="+", type=float, required=True, help="angles in setup joint order")
    parser.add_argument("--end-deg", nargs="+", type=float, required=True, help="angles in setup joint order")
    parser.add_argument("--duration", type=float, default=1.0, help="total move time in seconds")
    parser.add_argument("--samples", type=int, default=64, help="evenly spaced waypoints, including both endpoints")
    parser.add_argument("--out", type=Path, help="write desired motion and feedforward command to CSV (radians)")
    args = parser.parse_args()
    with (args.setup / "setup.toml").open("rb") as f:
        rig = tomllib.load(f)["robotd"]
    joints = rig["joints"]
    if len(args.start_deg) != len(joints) or len(args.end_deg) != len(joints):
        parser.error(f"provide one angle per joint, in order: {', '.join(joints)}")
    try:
        path = so101_feedforward(
            joints, np.radians(args.start_deg), np.radians(args.end_deg), args.duration, args.samples
        )
    except ValueError as error:
        parser.error(str(error))

    # robotd linearly interpolates samples, so these are its requested segment speeds.
    speed = np.max(np.abs(np.diff(path.command, axis=0) / np.diff(path.time)[:, None]), axis=0)
    lead = np.max(np.abs(path.command - path.position), axis=0)
    print("joint           peak command (rad/s)   peak command lead (deg)")
    for joint, rate, angle in zip(joints, speed, np.degrees(lead), strict=True):
        print(f"{joint:15} {rate:20.3f} {angle:25.2f}")
    outside = (path.command < rig["plan"]["q_min"]) | (path.command > rig["plan"]["q_max"])
    for issue, mask in (
        ("Outside plan position limits", outside.any(axis=0)),
        ("Above robotd command speed limit", speed > rig["safety"]["max_speed_rad_s"]),
    ):
        if mask.any():
            print(f"{issue}: {', '.join(np.asarray(joints)[mask])}")
    if args.out:
        columns = [
            "time_s",
            *[f"{j}_{field}" for field in ("ref_rad", "ref_rad_s", "ref_rad_s2", "cmd_rad") for j in joints],
        ]
        np.savetxt(
            args.out,
            np.column_stack((path.time, path.position, path.velocity, path.acceleration, path.command)),
            delimiter=",",
            header=",".join(columns),
            comments="",
        )
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
