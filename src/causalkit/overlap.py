"""Can the arms be compared at all? Propensity overlap and covariate balance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from causalkit.core.schema import CausalData
from causalkit.nuisance import Nuisances

IMBALANCED = 0.1
"""Common rule of thumb for an absolute standardised mean difference worth a second look."""


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish: how many equally weighted rows carry the same information."""
    return float(weights.sum() ** 2 / (weights**2).sum())


def balance_table(data: CausalData, weights: np.ndarray) -> list[dict[str, Any]]:
    """Standardised mean difference per covariate (and category), raw and weighted.

    Both columns divide by the unweighted SD, so they are on the same scale.
    """
    numeric = data.x[data.schema.numeric]
    columns = numeric.fillna(numeric.median())
    if data.schema.categorical:
        dummies = pd.get_dummies(data.x[data.schema.categorical], prefix_sep="=", dtype=float)
        columns = pd.concat([columns, dummies], axis=1)
    treated = data.t == 1
    rows = []
    for name in columns:
        v = columns[name].to_numpy(dtype=float)
        sd = np.sqrt((v[treated].var(ddof=1) + v[~treated].var(ddof=1)) / 2)

        def smd(w: np.ndarray, v: np.ndarray = v, sd: float = sd) -> float:
            means = [np.average(v[arm], weights=w[arm]) for arm in (~treated, treated)]
            return float((means[1] - means[0]) / sd) if sd > 0 else 0.0

        rows.append({"covariate": name, "raw": smd(np.ones(len(v))), "weighted": smd(weights)})
    return rows


def imbalanced(data: CausalData, weights: np.ndarray) -> list[str]:
    """Covariates that differ by more than the rule of thumb and more than chance explains."""
    chance = np.sqrt(1 / (data.t == 1).sum() + 1 / (data.t == 0).sum())
    limit = max(IMBALANCED, 3 * chance)
    return [r["covariate"] for r in balance_table(data, weights) if abs(r["weighted"]) > limit]


def overlap_report(nuisances: Nuisances, bins: int = 10) -> dict[str, Any]:
    data, e = nuisances.data, nuisances.raw_propensity
    clip = nuisances.config.clip
    edges = np.linspace(0, 1, bins + 1)
    counts = [np.histogram(e[data.t == arm], edges)[0] for arm in (0, 1)]
    return {
        "histogram": [
            {"from": float(edges[i]), "to": float(edges[i + 1])}
            | {"control": int(counts[0][i]), "treated": int(counts[1][i])}
            for i in range(bins)
        ],
        "clip": clip,
        "clipped_share": float(((e < clip) | (e > 1 - clip)).mean()),
        "effective_sample_size": {
            name: {
                "rows": int((data.t == arm).sum()),
                "effective": effective_sample_size(nuisances.weights[data.t == arm]),
            }
            for name, arm in (("control", 0), ("treated", 1))
        },
        "balance": balance_table(data, nuisances.weights),
    }
