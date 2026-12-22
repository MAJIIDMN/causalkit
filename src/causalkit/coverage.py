"""Do the intervals keep their promise? Repeat an analysis over seeds with a known truth."""

from __future__ import annotations

from typing import Any

import numpy as np

from causalkit.ate import estimate_effects
from causalkit.config import AnalysisConfig
from causalkit.core.registry import DATASETS, StageSpec
from causalkit.data.load import load_data
from causalkit.nuisance import Nuisances


def coverage(config: AnalysisConfig, seeds: int) -> list[dict[str, Any]]:
    """Bias, RMSE and 95% interval coverage per estimator over dataset seeds 0..seeds-1."""
    if config.data_schema.true_effect is None:
        raise ValueError("coverage needs `true_effect:` in the schema")
    if not DATASETS.accepts(config.dataset.impl, "seed"):
        raise ValueError(f"dataset {config.dataset.impl!r} has no seed to vary")
    runs = []
    for seed in range(seeds):
        spec = StageSpec(impl=config.dataset.impl, **config.dataset.params | {"seed": seed})
        data = load_data(spec, config.data_schema)
        effects = estimate_effects(config.ate, Nuisances(data, config.nuisance, seed))
        runs.append((data.true_ate, effects))

    rows = []
    for label in runs[0][1]:
        truth = np.array([t for t, _ in runs])
        error = np.array([effects[label].estimate for _, effects in runs]) - truth
        bounds = np.array([effects[label].interval for _, effects in runs])
        covered = (bounds[:, 0] <= truth) & (truth <= bounds[:, 1])
        rows.append(
            {
                "estimator": label,
                "mean_truth": float(truth.mean()),
                "bias": float(error.mean()),
                "rmse": float(np.sqrt((error**2).mean())),
                "mean_ci_width": float((bounds[:, 1] - bounds[:, 0]).mean()),
                "coverage": float(covered.mean()),
            }
        )
    return rows
