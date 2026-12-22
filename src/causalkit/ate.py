"""ATE stage: the average effect, with a 95% interval, under different assumptions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from causalkit.core.effects import Effect, contrast
from causalkit.core.registry import ATE, StageSpec
from causalkit.models import linear_encoder
from causalkit.nuisance import Nuisances


class IntervalParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ci: Literal["influence", "bootstrap"] = Field(
        "influence", description="bootstrap refits every model on each resample."
    )
    resamples: int = Field(200, ge=50, description="Bootstrap only.")


class Estimator:
    """A point estimate from one function, with either kind of interval around it."""

    def __init__(self, params: IntervalParams, method: Callable[[Nuisances], Effect]):
        self.params = params
        self.method = method

    def estimate(self, nuisances: Nuisances) -> Effect:
        effect = self.method(nuisances)
        if self.params.ci == "influence":
            return effect
        data = nuisances.data
        rng = np.random.default_rng(nuisances.seed)
        arms = [np.flatnonzero(data.t == arm) for arm in (0, 1)]
        draws = []
        for _ in range(self.params.resamples):
            rows = np.concatenate([rng.choice(arm, len(arm)) for arm in arms])
            draws.append(self.method(nuisances.on(data.take(rows))).estimate)
        low, high = np.quantile(draws, [0.025, 0.975])
        return Effect(
            effect.estimate,
            float(np.std(draws, ddof=1)),
            effect.control_mean,
            ci=(float(low), float(high)),
        )


def _naive(nuisances: Nuisances) -> Effect:
    return contrast(nuisances.data.y, nuisances.data.t)


@ATE.register("naive")
def naive(params) -> Estimator:
    """Treated mean minus control mean: right only when treatment was randomised."""
    return Estimator(IntervalParams(), _naive)


def _regression(nuisances: Nuisances) -> Effect:
    data = nuisances.data
    z = linear_encoder(data.schema.numeric, data.schema.categorical).fit_transform(data.x)
    # With centred covariates an arm's intercept is its mean outcome over the whole sample.
    z = np.column_stack([np.ones(len(data)), z - z.mean(axis=0)])
    fits = [_ols(z[data.t == arm], data.y[data.t == arm]) for arm in (0, 1)]
    (beta0, var0), (beta1, var1) = fits
    effect_by_row = z @ (beta1 - beta0)
    variance = var0 + var1 + effect_by_row.var(ddof=1) / len(data)
    return Effect(float(beta1[0] - beta0[0]), float(np.sqrt(variance)), float(beta0[0]))


def _ols(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Coefficients and the robust (HC1) variance of the intercept."""
    # One-hot columns are collinear with the intercept, hence the pseudo-inverse.
    inverse = np.linalg.pinv(z.T @ z, hermitian=True)
    beta = inverse @ z.T @ y
    leverage = z @ inverse[0]
    rank = np.linalg.matrix_rank(z)
    if len(y) <= rank:
        raise ValueError(f"regression adjustment has {len(y)} rows for {rank} coefficients per arm")
    residual = y - z @ beta
    return beta, float((leverage**2 * residual**2).sum() * len(y) / (len(y) - rank))


@ATE.register("regression", IntervalParams)
def regression(params: IntervalParams) -> Estimator:
    """Regression adjustment: a separate linear outcome model per arm, robust interval."""
    return Estimator(params, _regression)


def _ipw(nuisances: Nuisances) -> Effect:
    return contrast(nuisances.data.y, nuisances.data.t, nuisances.weights)


@ATE.register("ipw", IntervalParams)
def ipw(params: IntervalParams) -> Estimator:
    """Inverse propensity weighting with clipped, normalised weights."""
    return Estimator(params, _ipw)


def _aipw(nuisances: Nuisances) -> Effect:
    y0, y1 = nuisances.doubly_robust
    scores = y1 - y0
    se = scores.std(ddof=1) / np.sqrt(len(scores))
    return Effect(float(scores.mean()), float(se), float(y0.mean()))


@ATE.register("aipw", IntervalParams)
def aipw(params: IntervalParams) -> Estimator:
    """Doubly robust: outcome models corrected by weighted residuals, cross-fitted."""
    return Estimator(params, _aipw)


def estimate_effects(specs: list[StageSpec], nuisances: Nuisances) -> dict[str, Effect]:
    """Every listed estimator, by label, on one shared set of nuisance predictions."""
    return {spec.label: ATE.create(spec).estimate(nuisances) for spec in specs}
