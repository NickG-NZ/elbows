"""The tip-ceiling actuator levels and the task settings each needs. Self-contained (stdlib and elbows_sim only), so it
ships to Modal next to the training script.

- `stock`: the rig's servos as robotd drives them (elbows_sim's so101/actuators_robotd.toml).
- `fast3`: all of it three times faster (actuators_fast3.toml).
- `ideal`: no setpoint limit or response stage, 20 rad/s, 10x torque, a stiff loop (actuators_ideal.toml). It has no
  response stage, so the rig randomisation's `servo_response_scale` is turned off for it.
"""

from __future__ import annotations

import dataclasses
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS: dict[str, str | Path] = {
    "stock": "actuators_robotd.toml",
    "fast3": HERE / "actuators_fast3.toml",
    "ideal": HERE / "actuators_ideal.toml",
}
# The setpoint speed limit (rad/s) each level's servo model should assume, and its response frequency scale (0: no
# response stage): for the scripted expert's arrival predictions.
SERVO_MODEL = {
    "stock": {"max_speed": 4.0, "response_scale": 1.0},
    "fast3": {"max_speed": 12.0, "response_scale": 3.0},
    "ideal": {"max_speed": 20.0, "response_scale": 0.0},
}


# The SO-101 URDF's joint effort limit (10 N m) becomes MuJoCo's joint actuator force range and would cap `ideal`'s
# 23.54 N m. Levels listed here get a copy of the URDF with this effort limit instead.
URDF_EFFORT = {"ideal": 100.0}


def urdf_for(level: str) -> Path | None:
    """The arm's URDF for `level`: None (the stock one) unless the level needs a higher effort limit, then a copy of
    the stock URDF with that limit and absolute mesh paths, written to the temp directory."""
    if level not in URDF_EFFORT:
        return None
    from elbows_sim.robots.so101.robot import SOFT_FIN_URDF

    stock = Path(SOFT_FIN_URDF)
    text = stock.read_text()
    text = re.sub(r'effort="[0-9.]+"', f'effort="{URDF_EFFORT[level]:g}"', text)
    text = re.sub(
        r'filename="([^"/][^"]*)"',
        lambda match: f'filename="{(stock.parent / match.group(1)).resolve()}"',
        text,
    )
    out = Path(tempfile.gettempdir()) / f"so101_ceiling_{level}" / stock.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


def task_kwargs_for(level: str, task_kwargs: dict) -> dict:
    """`task_kwargs` with the level's actuators (and URDF effort limit), and no servo-response randomisation where
    there is no response stage."""
    kwargs = {**task_kwargs, "actuators": LEVELS[level]}
    urdf = urdf_for(level)
    if urdf is not None:
        kwargs["urdf"] = urdf
    randomisation = kwargs.get("randomisation")
    if SERVO_MODEL[level]["response_scale"] == 0.0 and randomisation is not None:
        if isinstance(randomisation, dict):
            kwargs["randomisation"] = {**randomisation, "servo_response_scale": 0.0}
        else:
            kwargs["randomisation"] = dataclasses.replace(randomisation, servo_response_scale=0.0)
    return kwargs


# s the servo model's arrival is corrected by (it takes tracking as perfect): stock measured in tip_expert.py; the
# faster levels from their `plan` arrival error in a quick trial.
ARRIVAL_BIAS = {"stock": 0.08, "fast3": 0.04, "ideal": 0.02}
