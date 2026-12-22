"""Seeded data with a known effect per row, to check estimators against the truth."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import brentq
from scipy.special import expit, logit

from causalkit.core.registry import DATASETS
from causalkit.core.schema import DataSchema

SEGMENTS = np.array(["a", "b", "c", "d"])


class SimulatorParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n: int = Field(10_000, ge=50, le=200_000)
    outcome: Literal["continuous", "binary"] = "continuous"
    base_rate: float = Field(0.15, gt=0, lt=1, description="Typical control rate (binary only).")
    effect: float = Field(0.5, description="Average effect; in probability units when binary.")
    heterogeneity: float = Field(0.0, ge=0, description="SD of the effect across rows.")
    treatment_rate: float = Field(0.5, gt=0, lt=1)
    confounding: float = Field(0.0, ge=0, description="0 = randomised; log-odds per SD of x1, x2.")
    hidden_confounding: float = Field(
        0.0, ge=0, description="Same, for a variable not in the data."
    )
    nonlinearity: float = Field(0.0, ge=0, description="Weight of x1 squared in the outcome.")
    noise: float = Field(1.0, gt=0, description="Outcome noise SD (continuous only).")
    seed: int = 0


def treatment_probability(score: np.ndarray, strength: float, rate: float) -> np.ndarray:
    """Logistic in `score`, with the intercept solved so the mean probability is `rate`."""
    if strength == 0:
        return np.full(len(score), rate)
    shifted = strength * score
    wide = 40 + np.abs(shifted).max()
    intercept = brentq(lambda a: expit(a + shifted).mean() - rate, -wide, wide)
    return expit(intercept + shifted)


def simulate(params: SimulatorParams) -> pd.DataFrame:
    """Columns x1..x5, segment, treatment, outcome, true_propensity, true_effect.

    x1 and x2 drive both treatment and outcome. The effect varies with x1, x3 and segment, so the
    rows with the highest outcome are not the rows with the highest effect. For binary outcomes the
    treated probability is clipped to [0, 1] and `true_effect` is what is left after clipping.
    """
    p = params
    rng = np.random.default_rng(p.seed)
    x = rng.normal(size=(p.n, 5))
    segment = rng.choice(4, p.n)
    hidden = rng.normal(size=p.n)

    selection = 0.8 * x[:, 0] + 0.6 * x[:, 1]
    # Dividing by the strength keeps `hidden` at its own scale inside a shared linear score.
    strength = p.confounding or p.hidden_confounding
    observed = selection if p.confounding else np.zeros(p.n)
    score = observed + (p.hidden_confounding / strength if strength else 0.0) * hidden
    propensity = treatment_probability(score, strength, p.treatment_rate)
    treatment = (rng.random(p.n) < propensity).astype(int)

    prognosis = (
        0.8 * x[:, 0]
        + 0.6 * x[:, 1]
        + 0.4 * (segment == 1)
        + p.nonlinearity * (x[:, 0] ** 2 - 1)
        + p.hidden_confounding * hidden
    )
    # Mean 0 and SD 1 in the population, so `effect` and `heterogeneity` mean what they say.
    modifier = 0.6 * x[:, 0] - 0.8 * x[:, 2] + 0.5 * ((segment == 2) - 0.25)
    effect = p.effect + p.heterogeneity * modifier / np.sqrt(1 + 0.25 * 0.1875)

    if p.outcome == "binary":
        control = expit(logit(p.base_rate) + 0.7 * prognosis)
        treated = np.clip(control + effect, 0, 1)
        effect = treated - control
        outcome = (rng.random(p.n) < np.where(treatment == 1, treated, control)).astype(int)
    else:
        outcome = prognosis + treatment * effect + p.noise * rng.normal(size=p.n)

    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(1, 6)])
    return frame.assign(
        segment=SEGMENTS[segment],
        treatment=treatment,
        outcome=outcome,
        true_propensity=propensity,
        true_effect=effect,
    )


class Simulator:
    def __init__(self, params: SimulatorParams):
        self.params = params

    def load(self) -> pd.DataFrame:
        return simulate(self.params)


@DATASETS.register("simulator", SimulatorParams)
def simulator(params: SimulatorParams, schema: DataSchema | None = None) -> Simulator:
    """Seeded rows with known effects; confounding, heterogeneity and noise are params."""
    return Simulator(params)
