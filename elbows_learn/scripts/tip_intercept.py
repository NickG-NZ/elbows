"""Paired, one-axis intercept experiment. Run with uv run python elbows_learn/scripts/tip_intercept.py."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Trials:
    tip_x: np.ndarray  # metres, [time in milliseconds, trial]
    close_ms: np.ndarray
    disturbed: np.ndarray


def make_trials(seed: int, count: int) -> Trials:
    rng = np.random.default_rng(seed)
    close_ms = rng.integers(210, 351, count)
    onset_ms = close_ms - rng.integers(70, 191, count)
    disturbed = np.arange(count) % 2 == 0
    # Uniform slender rod rotating about its base. Give it a lateral kick mid-approach.
    length = 0.12
    angle = np.zeros(count)
    velocity = np.zeros(count)
    kick = disturbed * rng.choice([-1, 1], count) * rng.uniform(0.6, 2.5, count)
    tip_x = np.empty((close_ms.max() + 1, count))
    for ms in range(len(tip_x)):
        tip_x[ms] = length * np.sin(angle)
        velocity += np.where(ms == onset_ms, kick, 0)
        velocity += 0.001 * 1.5 * 9.81 / length * np.sin(angle)
        angle += 0.001 * velocity
    return Trials(tip_x, close_ms, disturbed)


def evaluate(
    trials: Trials, period_ms: int | None, delay_ms: int, predict: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Track observed tip displacement with bounded offset and fingertip speed until closure."""
    hand = np.zeros(len(trials.close_ms))
    target = hand.copy()
    errors = hand.copy()
    peak_offset = hand.copy()
    for ms, tip in enumerate(trials.tip_x):
        closing = trials.close_ms == ms
        errors[closing] = abs(hand[closing] - tip[closing])
        active = trials.close_ms > ms
        if period_ms is not None and ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            target = trials.tip_x[capture]
            if predict and capture >= period_ms:
                speed = (target - trials.tip_x[capture - period_ms]) / period_ms
                # Time to closure comes from the nominal plan and is available at inference.
                target = target + speed * np.maximum(trials.close_ms - capture, 0)
            target = target.clip(-0.06, 0.06)
        hand += active * np.clip(target - hand, -0.0004, 0.0004)
        peak_offset = np.maximum(peak_offset, abs(hand))
    return errors, peak_offset


def main() -> None:
    trials = make_trials(seed=17, count=2000)
    print("policy           sample_ms delay_ms  tipped_aligned  clean_aligned  clean_peak_mm")
    for label, period, delay, predict in [
        ("nominal", None, 0, False),
        ("slow tracker", 100, 20, False),
        ("fast tracker", 33, 20, False),
        ("predictive", 33, 20, True),
        ("late tracker", 33, 60, False),
        ("ideal sensing", 1, 0, False),
    ]:
        errors, peak = evaluate(trials, period, delay, predict)
        aligned = errors <= 0.012
        print(
            f"{label:16} {period!s:>9} {delay:8}  {aligned[trials.disturbed].mean():14.1%}"
            f"  {aligned[~trials.disturbed].mean():13.1%}  {1000 * peak[~trials.disturbed].max():13.1f}"
        )


if __name__ == "__main__":
    main()
