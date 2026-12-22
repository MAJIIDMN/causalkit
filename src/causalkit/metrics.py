"""Metric stage: how well predicted effects rank rows, judged on held-out data.

Nobody's own effect is observed, so ranking metrics compare the treated and control rows among the
top-ranked. That is only fair when treatment was randomised, or when `weights` undo the selection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from causalkit.core.effects import contrast
from causalkit.core.registry import METRICS


@dataclass(frozen=True)
class Curve:
    """Points from (0, 0) to the whole sample; `fraction` is the share of rows targeted."""

    fraction: np.ndarray
    value: np.ndarray

    @property
    def area(self) -> float:
        return float(np.trapezoid(self.value, self.fraction))

    @property
    def area_over_random(self) -> float:
        """Area above the straight line that a random ranking follows on average."""
        return self.area - float(self.value[-1]) / 2


@dataclass(frozen=True)
class Ranking:
    """Predicted effects next to what happened to the same rows."""

    score: np.ndarray
    y: np.ndarray
    t: np.ndarray
    weights: np.ndarray | None = None
    """Inverse propensities for observational data; None means randomised."""
    true_effect: np.ndarray | None = None

    def take(self, rows: np.ndarray) -> Ranking:
        def pick(values: np.ndarray | None) -> np.ndarray | None:
            return None if values is None else values[rows]

        return Ranking(
            self.score[rows], self.y[rows], self.t[rows], pick(self.weights), pick(self.true_effect)
        )

    def top(self, share: float) -> Ranking:
        n = int(len(self.score) * share)
        return self.take(np.argsort(-self.score, kind="stable")[:n])

    @cached_property
    def _totals(self) -> tuple[np.ndarray, ...]:
        """Share of rows, then n and outcome sum per arm, at each distinct score from the top."""
        order = np.argsort(-self.score, kind="stable")
        score, y, t = self.score[order], self.y[order], self.t[order]
        w = np.ones(len(y))
        if self.weights is not None:
            w = self.weights[order].astype(float)
            # Rescaled to the arm sizes, so constant weights change nothing.
            for arm in (0, 1):
                w[t == arm] *= (t == arm).sum() / w[t == arm].sum()
        # Tied rows enter together: their order says nothing.
        last = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]
        sums = [np.cumsum(v)[last] for v in (w * t, w * (1 - t), w * t * y, w * (1 - t) * y)]
        return tuple(np.r_[0.0, v] for v in ((last + 1) / len(y), *sums))

    @cached_property
    def qini_curve(self) -> Curve:
        """Extra outcomes per row of the sample: (Y_t - Y_c * N_t / N_c) / N among the top rows."""
        fraction, n1, n0, y1, y0 = self._totals
        return Curve(fraction, (y1 - y0 * _ratio(n1, n0)) / len(self.y))

    @cached_property
    def gain_curve(self) -> Curve:
        """Cumulative gain: (Y_t / N_t - Y_c / N_c) among the top rows, times their share."""
        fraction, n1, n0, y1, y0 = self._totals
        return Curve(fraction, (_ratio(y1, n1) - _ratio(y0, n0)) * fraction)


def observed_effect(ranking: Ranking) -> float | None:
    """Treated minus control among these rows; None with fewer than 2 rows in an arm."""
    if min(ranking.t.sum(), (1 - ranking.t).sum()) < 2:
        return None
    return contrast(ranking.y, ranking.t, ranking.weights).estimate


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


@METRICS.register("qini")
def qini(params) -> Callable[[Ranking], float]:
    """Area between the Qini curve and random targeting, in outcomes per row; 0 = random."""
    return lambda ranking: ranking.qini_curve.area_over_random


@METRICS.register("qini_normalized")
def qini_normalized(params) -> Callable[[Ranking], float | None]:
    """Qini area over that of a perfect ranking (scikit-uplift's score); randomised 0/1 only."""

    def score(r: Ranking) -> float | None:
        if r.weights is not None or not np.isin(r.y, (0, 1)).all():
            return None
        perfect = Ranking(r.y * (2 * r.t - 1), r.y, r.t).qini_curve.area_over_random
        return r.qini_curve.area_over_random / perfect if perfect else None

    return score


@METRICS.register("auuc")
def auuc(params) -> Callable[[Ranking], float]:
    """Area under the cumulative gain curve; random targeting scores half the average effect."""
    return lambda ranking: ranking.gain_curve.area


class TopParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    k: float = Field(0.3, gt=0, le=1, description="Share of rows taken from the top.")


@METRICS.register("uplift_at_k", TopParams)
def uplift_at_k(params: TopParams) -> Callable[[Ranking], float | None]:
    """Observed effect among the top share `k` of the ranking."""

    return lambda ranking: observed_effect(ranking.top(params.k))


@METRICS.register("pehe")
def pehe(params) -> Callable[[Ranking], float | None]:
    """Root mean squared error against the true effect per row; simulated data only."""

    def score(ranking: Ranking) -> float | None:
        if ranking.true_effect is None:
            return None
        return float(np.sqrt(np.mean((ranking.score - ranking.true_effect) ** 2)))

    return score


def bootstrap_intervals(
    metrics: dict[str, Callable[[Ranking], float | None]],
    ranking: Ranking,
    resamples: int,
    seed: int = 0,
) -> dict[str, list[float] | None]:
    """95% percentile interval per metric over the same resampled rows, for a fixed model.

    They cover the luck of the test rows, not of the training rows.
    """
    rng = np.random.default_rng(seed)
    arms = [np.flatnonzero(ranking.t == arm) for arm in (0, 1)]
    draws: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(resamples):
        sample = ranking.take(np.concatenate([rng.choice(arm, len(arm)) for arm in arms]))
        for name, metric in metrics.items():
            value = metric(sample)
            if value is not None:
                draws[name].append(value)
    return {
        name: [float(q) for q in np.quantile(values, [0.025, 0.975])] if values else None
        for name, values in draws.items()
    }


def gain_table(ranking: Ranking, groups: int = 10) -> list[dict[str, Any]]:
    """Observed effect per tenth of the ranking, best first, and for everyone up to there."""
    order = np.argsort(-ranking.score, kind="stable")
    ends = np.linspace(0, len(order), groups + 1).astype(int)

    return [
        {
            "top_share": ends[i + 1] / len(order),
            "rows": int(ends[i + 1] - ends[i]),
            "mean_predicted": float(ranking.score[order[ends[i] : ends[i + 1]]].mean()),
            "observed": observed_effect(ranking.take(order[ends[i] : ends[i + 1]])),
            "observed_so_far": observed_effect(ranking.take(order[: ends[i + 1]])),
        }
        for i in range(groups)
        if ends[i + 1] > ends[i]
    ]
