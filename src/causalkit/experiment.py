"""Experiment stage: read a randomised test."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from causalkit.core.effects import contrast
from causalkit.core.registry import EXPERIMENTS
from causalkit.core.schema import CausalData
from causalkit.power import detectable_effect

SRM_ALPHA = 0.001
"""Strict on purpose: the check runs on every experiment, and a failure voids the result."""


def srm_check(treated: int, control: int, treated_share: float) -> dict[str, Any]:
    """Chi-square test of the arm sizes against the planned split (sample ratio mismatch)."""
    n = treated + control
    expected = [n * (1 - treated_share), n * treated_share]
    p = float(stats.chisquare([control, treated], expected).pvalue)
    return {"planned_treated_share": treated_share, "p_value": p, "mismatch": p < SRM_ALPHA}


class DiffInMeansParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    treated_share: float = Field(0.5, gt=0, lt=1, description="Planned share, for the SRM check.")
    power: float = Field(0.8, gt=0.5, lt=1, description="For the minimum detectable effect.")


class DiffInMeans:
    def __init__(self, params: DiffInMeansParams):
        self.params = params

    def analyse(self, data: CausalData) -> dict[str, Any]:
        y1, y0 = data.y[data.t == 1], data.y[data.t == 0]
        effect = contrast(data.y, data.t)
        low, high = effect.interval
        return {
            "treated": {"n": len(y1), "mean": float(y1.mean())},
            "control": {"n": len(y0), "mean": float(y0.mean())},
            "difference": effect.estimate,
            "ci": [low, high],
            "p_value": effect.p_value,
            "relative_lift": relative_lift(y1, y0),
            "srm": srm_check(len(y1), len(y0), self.params.treated_share),
            "detectable_effect": {
                "power": self.params.power,
                "difference": detectable_effect(
                    float(y0.std(ddof=1)), len(y1), len(y0), self.params.power
                ),
            },
        }


def relative_lift(y1: np.ndarray, y0: np.ndarray) -> dict[str, Any] | None:
    """Difference over the control mean with a delta-method 95% interval.

    None when the control mean is not clearly above zero: the ratio then has no usable interval.
    """
    m1, m0 = y1.mean(), y0.mean()
    v1, v0 = y1.var(ddof=1) / len(y1), y0.var(ddof=1) / len(y0)
    if m0 <= 1.96 * np.sqrt(v0):
        return None
    lift = float(m1 / m0 - 1)
    margin = 1.96 * float(np.sqrt(v1 / m0**2 + v0 * m1**2 / m0**4))
    return {"estimate": lift, "ci": [lift - margin, lift + margin]}


@EXPERIMENTS.register("diff_in_means", DiffInMeansParams)
def diff_in_means(params: DiffInMeansParams) -> DiffInMeans:
    """Difference in means with a Welch interval, relative lift, SRM check and detectable effect."""
    return DiffInMeans(params)
