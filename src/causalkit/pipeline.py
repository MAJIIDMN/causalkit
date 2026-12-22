"""Run the sections of an analysis and collect everything a report needs in one JSON-ready dict."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from causalkit.ate import estimate_effects
from causalkit.config import AnalysisConfig
from causalkit.core.effects import Effect
from causalkit.core.registry import CATE, EXPERIMENTS, METRICS, SENSITIVITY
from causalkit.core.schema import CausalData
from causalkit.data.load import load_data
from causalkit.metrics import Ranking, bootstrap_intervals, gain_table
from causalkit.nuisance import Nuisances
from causalkit.overlap import IMBALANCED, balance_table, overlap_report
from causalkit.policy import policy_table

SECTIONS = ("experiment", "estimate", "uplift", "sensitivity")


def run(config: AnalysisConfig, sections: Sequence[str] = SECTIONS) -> dict[str, Any]:
    unknown = sorted(set(sections) - set(SECTIONS))
    if unknown:
        raise ValueError(f"unknown sections {unknown}; choose from {list(SECTIONS)}")
    started = time.perf_counter()
    data = load_data(config.dataset, config.data_schema)
    out: dict[str, Any] = {
        "name": config.name,
        "description": config.description,
        "seed": config.seed,
        "data": _describe(data, config),
    }
    if "experiment" in sections:
        out["experiment"] = EXPERIMENTS.create(config.experiment).analyse(data)
    if "estimate" in sections or "sensitivity" in sections:
        nuisances = Nuisances(data, config.nuisance, config.seed)
        effects = estimate_effects(config.ate, nuisances)
        out["ate"] = [_effect_row(name, e, data.true_ate) for name, e in effects.items()]
        if "estimate" in sections:
            out["overlap"] = overlap_report(nuisances)
        if "sensitivity" in sections:
            out["sensitivity"] = {
                spec.label: {"impl": spec.impl} | SENSITIVITY.create(spec).assess(data, effects)
                for spec in config.sensitivity
            }
    if "uplift" in sections:
        out |= _uplift(data, config)
    out["seconds"] = round(time.perf_counter() - started, 1)
    return out


def _describe(data: CausalData, config: AnalysisConfig) -> dict[str, Any]:
    rows = pd.util.hash_pandas_object(data.frame, index=False).to_numpy()
    return {
        "dataset": config.dataset.label,
        "rows": len(data),
        "treated": int(data.t.sum()),
        "control": int((1 - data.t).sum()),
        "outcome": data.schema.outcome,
        "outcome_type": "binary" if data.binary_outcome else "continuous",
        "covariates": data.schema.covariates,
        "true_ate": data.true_ate,
        "hash": hashlib.sha256(rows.tobytes()).hexdigest()[:12],
    }


def _effect_row(name: str, effect: Effect, truth: float | None) -> dict[str, Any]:
    low, high = effect.interval
    row = {
        "estimator": name,
        "estimate": effect.estimate,
        "se": effect.se,
        "ci": [low, high],
        "control_mean": effect.control_mean,
    }
    if truth is not None:
        row |= {"bias": effect.estimate - truth, "covers_truth": bool(low <= truth <= high)}
    return row


def _uplift(data: CausalData, config: AnalysisConfig) -> dict[str, Any]:
    """Fit on one part, then rank, score and price the other part."""
    uplift = config.uplift
    strata = data.t * 2 + data.y.astype(int) if data.binary_outcome else data.t
    if np.unique(strata, return_counts=True)[1].min() < 2:
        strata = data.t
    train_rows, test_rows = train_test_split(
        np.arange(len(data)), test_size=uplift.test_size, random_state=config.seed, stratify=strata
    )
    train, test = data.take(train_rows), data.take(test_rows)
    nuisances = Nuisances(train, config.nuisance, config.seed)

    weights = None
    if uplift.weighting == "ipw":
        model = nuisances.propensity_model().fit(train.frame, train.t)
        e = nuisances.clip(model.predict(test.frame))
        weights = np.where(test.t == 1, 1 / e, 1 / (1 - e))
    balance = balance_table(test, np.ones(len(test)) if weights is None else weights)

    rankings = {
        spec.label: Ranking(
            CATE.create(spec).fit(nuisances).predict(test.x),
            test.y,
            test.t,
            weights,
            test.true_effect,
        )
        for spec in uplift.learners
    }
    metrics = {spec.label: METRICS.create(spec) for spec in uplift.metrics}
    learners = []
    for name, ranking in rankings.items():
        intervals = bootstrap_intervals(metrics, ranking, uplift.bootstrap, config.seed)
        scores = {
            label: {"value": metric(ranking), "ci": intervals[label]}
            for label, metric in metrics.items()
        }
        learners.append(
            {
                "learner": name,
                "mean_predicted": float(ranking.score.mean()),
                "metrics": scores,
                "gain": gain_table(ranking),
            }
        )
    out: dict[str, Any] = {
        "uplift": {
            "train_rows": len(train),
            "test_rows": len(test),
            "weighting": uplift.weighting,
            "imbalanced": [r["covariate"] for r in balance if abs(r["weighted"]) > IMBALANCED],
            "learners": learners,
        }
    }
    if config.policy is not None:
        out["policy"] = {
            "costs": config.policy.costs.model_dump(),
            "rows": policy_table(config.policy.rules, rankings, config.policy.costs),
        }
    return out
