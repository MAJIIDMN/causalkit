"""An effect with its uncertainty, and the treated-minus-control contrast every stage shares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Effect:
    estimate: float
    se: float
    control_mean: float
    """Mean outcome without treatment, the base for relative effects."""
    df: float = np.inf
    ci: tuple[float, float] | None = None
    """95% interval; derived from `se` and `df` unless the method supplies its own."""

    @property
    def interval(self) -> tuple[float, float]:
        if self.ci is not None:
            return self.ci
        margin = stats.t.ppf(0.975, self.df) * self.se
        return self.estimate - margin, self.estimate + margin

    @property
    def p_value(self) -> float:
        if self.se == 0:
            return 1.0 if self.estimate == 0 else 0.0
        return float(2 * stats.t.sf(abs(self.estimate / self.se), self.df))


def comparable(t: np.ndarray) -> bool:
    """Whether both arms have the 2 rows a contrast needs."""
    treated = int((t == 1).sum())
    return min(treated, len(t) - treated) >= 2


def contrast(y: np.ndarray, t: np.ndarray, weights: np.ndarray | None = None) -> Effect:
    """Treated mean minus control mean: Welch without weights, normalised (Hajek) with them.

    The weighted standard error treats the weights as known.
    """
    treated = t == 1
    if not comparable(t):
        raise ValueError("a contrast needs at least 2 rows in each arm")
    if weights is None:
        y1, y0 = y[treated], y[~treated]
        v1, v0 = y1.var(ddof=1) / len(y1), y0.var(ddof=1) / len(y0)
        total = v1 + v0
        df = total**2 / (v1**2 / (len(y1) - 1) + v0**2 / (len(y0) - 1)) if total else np.inf
        return Effect(y1.mean() - y0.mean(), float(np.sqrt(total)), y0.mean(), df=float(df))
    means, variance = [], 0.0
    for arm in (~treated, treated):
        w = weights[arm]
        mean = np.average(y[arm], weights=w)
        means.append(float(mean))
        variance += float((w**2 * (y[arm] - mean) ** 2).sum() / w.sum() ** 2)
    return Effect(means[1] - means[0], float(np.sqrt(variance)), means[0])
