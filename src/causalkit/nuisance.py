"""Cross-fitted propensities and outcome predictions, computed once and shared by estimators."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import cached_property

import numpy as np
from sklearn.model_selection import StratifiedKFold

from causalkit.config import NuisanceConfig
from causalkit.core.registry import OUTCOMES, PROPENSITY, StageSpec
from causalkit.core.schema import CausalData
from causalkit.models import Expectation


def inverse_propensity(t: np.ndarray, propensity: np.ndarray) -> np.ndarray:
    return np.where(t == 1, 1 / propensity, 1 / (1 - propensity))


class Nuisances:
    """Every prediction for a row comes from models that did not see that row.

    Values are computed on first use, so an estimator pays only for what it reads.
    """

    def __init__(self, data: CausalData, config: NuisanceConfig, seed: int = 0):
        smallest = min(int(data.t.sum()), int((1 - data.t).sum()))
        if smallest < config.folds:
            raise ValueError(
                f"{config.folds} folds need {config.folds} rows per arm; one has {smallest}"
            )
        self.data = data
        self.config = config
        self.seed = seed

    def on(self, data: CausalData) -> Nuisances:
        """The same models for other rows, not fitted yet."""
        return Nuisances(data, self.config, self.seed)

    def with_outcome(self, spec: StageSpec) -> Nuisances:
        """The same rows with another outcome model, not fitted yet."""
        return Nuisances(self.data, self.config.model_copy(update={"outcome": spec}), self.seed)

    def propensity_model(self):
        """Unfitted propensity model."""
        return PROPENSITY.create(self.config.propensity, schema=self.data.schema, seed=self.seed)

    def clip(self, propensity: np.ndarray) -> np.ndarray:
        return np.clip(propensity, self.config.clip, 1 - self.config.clip)

    def _folds(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        data = self.data
        strata = data.t
        if data.binary_outcome:
            both = data.t * 2 + data.y.astype(int)
            if np.unique(both, return_counts=True)[1].min() >= self.config.folds:
                strata = both
        folds = StratifiedKFold(self.config.folds, shuffle=True, random_state=self.seed)
        return folds.split(strata, strata)

    @cached_property
    def raw_propensity(self) -> np.ndarray:
        out = np.empty(len(self.data))
        for train, test in self._folds():
            model = self.propensity_model()
            model.fit(self.data.frame.iloc[train], self.data.t[train])
            out[test] = model.predict(self.data.frame.iloc[test])
        return out

    @property
    def propensity(self) -> np.ndarray:
        return self.clip(self.raw_propensity)

    @cached_property
    def weights(self) -> np.ndarray:
        """Inverse probability of the arm each row is in."""
        return inverse_propensity(self.data.t, self.propensity)

    @cached_property
    def outcomes(self) -> tuple[np.ndarray, np.ndarray]:
        """Predicted outcome per row without and with treatment."""
        data = self.data
        out = np.empty((2, len(data)))
        for train, test in self._folds():
            for arm in (0, 1):
                rows = train[data.t[train] == arm]
                model = self.outcome_model().fit(data.x.iloc[rows], data.y[rows])
                out[arm, test] = model.predict(data.x.iloc[test])
        return out[0], out[1]

    def outcome_model(
        self, spec: StageSpec | None = None, binary: bool | None = None, extra: Sequence[str] = ()
    ) -> Expectation:
        """Unfitted regression on the covariates, plus `extra` numeric columns.

        Defaults to the configured outcome model and the type of the outcome column.
        """
        schema = self.data.schema
        return OUTCOMES.create(
            spec or self.config.outcome,
            numeric=[*schema.numeric, *extra],
            categorical=schema.categorical,
            binary=self.data.binary_outcome if binary is None else binary,
            seed=self.seed,
        )

    @cached_property
    def doubly_robust(self) -> tuple[np.ndarray, np.ndarray]:
        """AIPW scores per row for the outcome without and with treatment.

        Their means estimate the average potential outcomes, and stay consistent when either the
        propensity or the outcome model is right.
        """
        (mu0, mu1), t, y, e = self.outcomes, self.data.t, self.data.y, self.propensity
        return mu0 + (1 - t) * (y - mu0) / (1 - e), mu1 + t * (y - mu1) / e
