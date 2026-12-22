"""Sample sizes for a two-arm test (normal approximation, two-sided)."""

from __future__ import annotations

import math
from typing import NamedTuple

from scipy.stats import norm


class SampleSize(NamedTuple):
    treated: int
    control: int


def _z(power: float, alpha: float) -> float:
    if not (0 < alpha < 1 and alpha < power < 1):
        raise ValueError("need 0 < alpha < power < 1")
    return float(norm.ppf(1 - alpha / 2) + norm.ppf(power))


def _size(
    var_treated: float,
    var_control: float,
    effect: float,
    power: float,
    alpha: float,
    treated_share: float,
) -> SampleSize:
    if effect == 0:
        raise ValueError("the minimum effect must not be 0")
    if not 0 < treated_share < 1:
        raise ValueError("treated_share must be between 0 and 1")
    spread = var_treated / treated_share + var_control / (1 - treated_share)
    total = _z(power, alpha) ** 2 * spread / effect**2
    return SampleSize(math.ceil(total * treated_share), math.ceil(total * (1 - treated_share)))


def sample_size_proportions(
    baseline: float,
    effect: float,
    power: float = 0.8,
    alpha: float = 0.05,
    treated_share: float = 0.5,
) -> SampleSize:
    """Rows per arm to detect an absolute change `effect` of a rate, with unpooled variances."""
    treated = baseline + effect
    if not (0 < baseline < 1 and 0 < treated < 1):
        raise ValueError("baseline and baseline + effect must be between 0 and 1")
    return _size(
        treated * (1 - treated), baseline * (1 - baseline), effect, power, alpha, treated_share
    )


def sample_size_means(
    sd: float,
    effect: float,
    power: float = 0.8,
    alpha: float = 0.05,
    treated_share: float = 0.5,
) -> SampleSize:
    """Rows per arm to detect a difference `effect` between means with a common SD."""
    if sd <= 0:
        raise ValueError("sd must be positive")
    return _size(sd**2, sd**2, effect, power, alpha, treated_share)


def detectable_effect(
    sd: float, n_treated: int, n_control: int, power: float = 0.8, alpha: float = 0.05
) -> float:
    """Smallest true difference a test of this size finds with probability `power`."""
    return _z(power, alpha) * sd * math.sqrt(1 / n_treated + 1 / n_control)
