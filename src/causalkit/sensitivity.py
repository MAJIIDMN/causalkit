"""Sensitivity stage: how strong would an unmeasured confounder have to be?"""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from causalkit.core.effects import Effect
from causalkit.core.registry import SENSITIVITY
from causalkit.core.schema import CausalData
from causalkit.models import linear_encoder


def e_value(risk_ratio: float, low: float, high: float) -> tuple[float, float]:
    """VanderWeele and Ding (2017): E-values of the estimate and of the interval's nearer end.

    The E-value is the risk ratio a hidden confounder needs with both treatment and outcome to
    explain the result away. 1 means no confounding is needed.
    """

    def single(rr: float) -> float:
        rr = max(rr, 1 / rr)
        return float(rr + np.sqrt(rr * (rr - 1)))

    if low <= 1 <= high:
        return single(risk_ratio), 1.0
    return single(risk_ratio), single(low if risk_ratio > 1 else high)


class EValueParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    estimator: str | None = Field(None, description="Label from `ate`; default the last one.")


class EValue:
    def __init__(self, params: EValueParams):
        self.params = params

    def assess(self, data: CausalData, effects: dict[str, Effect]) -> dict[str, Any]:
        label = self.params.estimator or list(effects)[-1]
        if label not in effects:
            raise ValueError(f"e_value: no estimate named {label!r}, have {list(effects)}")
        effect = effects[label]
        if data.binary_outcome and effect.control_mean <= 0:
            # Weighted and doubly robust estimates of a rare outcome's risk can fall below zero.
            return {"estimator": label, "e_value": None}
        if data.binary_outcome:
            ratios = [
                (effect.control_mean + d) / effect.control_mean
                for d in (effect.estimate, *effect.interval)
            ]
            # A limit below zero risk is impossible; keep it as a strong protective ratio.
            rr, low, high = (max(r, 1e-6) for r in ratios)
            scale = "risk ratio against the estimated control risk"
        else:
            sd = np.sqrt(np.mean([data.y[data.t == arm].var(ddof=1) for arm in (0, 1)]))
            d, se = effect.estimate / sd, effect.se / sd
            rr = float(np.exp(0.91 * d))
            low, high = (float(np.exp(0.91 * d + sign * 1.78 * se)) for sign in (-1, 1))
            scale = "approximate risk ratio exp(0.91 d) of the standardised effect d"
        point, limit = e_value(rr, low, high)
        return {
            "estimator": label,
            "scale": scale,
            "risk_ratio": rr,
            "risk_ratio_ci": [low, high],
            "e_value": point,
            "e_value_ci": limit,
        }


@SENSITIVITY.register("e_value", EValueParams)
def e_value_stage(params: EValueParams) -> EValue:
    """E-value of one ATE estimate and of its interval."""
    return EValue(params)


def robustness_value(t_statistic: float, dof: int, q: float = 1.0, alpha: float = 1.0) -> float:
    """Cinelli and Hazlett (2020): the partial R2 a confounder needs with both treatment and
    outcome to cut the estimate by a share `q`; with `alpha` < 1, to make it insignificant.
    """
    f = q * abs(t_statistic) / np.sqrt(dof)
    critical = abs(stats.t.ppf(alpha / 2, dof - 1)) / np.sqrt(dof - 1) if alpha < 1 else 0.0
    excess = f - critical
    if excess <= 0:
        return 0.0
    if critical and f > 1 / critical:
        # Only the confounder's link with the treatment limits the bias here.
        return float((f**2 - critical**2) / (1 + f**2))
    return float(2 / (1 + np.sqrt(1 + 4 / excess**2)))


def adjusted_estimate(
    estimate: float, se: float, dof: int, r2_treatment: float, r2_outcome: float
) -> float:
    """The estimate after a confounder of this strength that works against it."""
    bias = se * np.sqrt(dof) * np.sqrt(r2_outcome * r2_treatment / (1 - r2_treatment))
    return float(np.sign(estimate) * (abs(estimate) - bias))


def benchmark_bounds(r2_treatment: float, r2_outcome: float, times: float) -> tuple | None:
    """Partial R2 of a confounder `times` as strong as an observed covariate.

    None when no confounder can be that strong.
    """
    treatment = times * r2_treatment / (1 - r2_treatment)
    if treatment >= 1:
        return None
    shared = (times * r2_treatment**2) / ((1 - times * r2_treatment) * (1 - r2_treatment))
    if shared >= 1:
        return None
    outcome = ((np.sqrt(times) + np.sqrt(shared)) / np.sqrt(1 - shared)) ** 2
    return treatment, float(min(1.0, outcome * r2_outcome / (1 - r2_outcome)))


def _residual_ss(z: np.ndarray, y: np.ndarray) -> float:
    return float(((y - z @ np.linalg.lstsq(z, y, rcond=None)[0]) ** 2).sum())


class OmittedVariableParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grid: list[Annotated[float, Field(ge=0, lt=1)]] = Field(
        [0.01, 0.05, 0.1, 0.2, 0.3], description="Partial R2 values to try."
    )
    benchmarks: int = Field(3, ge=0, description="Strongest covariates to compare with.")
    times: list[float] = Field([1, 3], description="Multiples of a covariate's strength.")


class OmittedVariable:
    """Bias bounds for the coefficient of treatment in one linear regression with all covariates."""

    def __init__(self, params: OmittedVariableParams):
        self.params = params

    def assess(self, data: CausalData, effects: dict[str, Effect]) -> dict[str, Any]:
        schema, p = data.schema, self.params

        def design(columns: list[str]) -> np.ndarray:
            numeric = [c for c in schema.numeric if c in columns]
            categorical = [c for c in schema.categorical if c in columns]
            ones = np.ones((len(data), 1))
            if not columns:
                return ones
            return np.hstack([ones, linear_encoder(numeric, categorical).fit_transform(data.x)])

        z, t = design(schema.covariates), data.t.astype(float)
        zt = np.column_stack([t, z])
        dof = len(data) - np.linalg.matrix_rank(zt)
        if dof < 2:
            raise ValueError("omitted_variable needs more rows than coefficients")
        t_ss, y_ss = _residual_ss(z, t), _residual_ss(zt, data.y)
        estimate = float(np.linalg.lstsq(zt, data.y, rcond=None)[0][0])
        se = float(np.sqrt(y_ss / dof / t_ss))
        t_statistic = estimate / se

        strengths = []
        for name in schema.covariates:
            rest = design([c for c in schema.covariates if c != name])
            strengths.append(
                (
                    name,
                    1 - t_ss / _residual_ss(rest, t),
                    1 - y_ss / _residual_ss(np.column_stack([t, rest]), data.y),
                )
            )
        strengths.sort(key=lambda s: s[1] * s[2], reverse=True)

        def adjusted(r2_treatment: float, r2_outcome: float) -> float:
            return adjusted_estimate(estimate, se, dof, r2_treatment, r2_outcome)

        benchmarks = []
        for name, r2_treatment, r2_outcome in strengths[: p.benchmarks]:
            for times in p.times:
                bound = benchmark_bounds(max(r2_treatment, 0.0), max(r2_outcome, 0.0), times)
                benchmarks.append(
                    {"covariate": name, "times": times}
                    | {"r2_treatment": bound[0] if bound else None}
                    | {"r2_outcome": bound[1] if bound else None}
                    | {"adjusted": adjusted(*bound) if bound else None}
                )
        return {
            "estimate": estimate,
            "se": se,
            "dof": int(dof),
            "partial_r2": t_statistic**2 / (t_statistic**2 + dof),
            "robustness_value": robustness_value(t_statistic, dof),
            "robustness_value_significance": robustness_value(t_statistic, dof, alpha=0.05),
            "grid": [
                {"r2_treatment": d, "adjusted": [adjusted(d, o) for o in p.grid]} for d in p.grid
            ],
            "grid_r2_outcome": p.grid,
            "benchmarks": benchmarks,
        }


@SENSITIVITY.register("omitted_variable", OmittedVariableParams)
def omitted_variable(params: OmittedVariableParams) -> OmittedVariable:
    """Robustness value, partial R2 grid and observed covariates as benchmarks."""
    return OmittedVariable(params)
