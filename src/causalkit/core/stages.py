"""Stage contracts. Implementations register in `causalkit.core.registry` and are picked by name."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from causalkit.core.effects import Effect
from causalkit.core.schema import CausalData

if TYPE_CHECKING:
    from causalkit.metrics import Ranking
    from causalkit.nuisance import Nuisances


class Dataset(Protocol):
    def load(self) -> pd.DataFrame:
        """Raw rows; `causalkit.data.validate` checks them against the schema afterwards."""
        ...


class Experiment(Protocol):
    def analyse(self, data: CausalData) -> dict[str, Any]:
        """JSON-ready summary of a randomised test."""
        ...


class Propensity(Protocol):
    def fit(self, frame: pd.DataFrame, t: np.ndarray) -> Propensity: ...

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """P(treated) per row. Gets the whole frame, so a known column can be read from it."""
        ...


class Outcome(Protocol):
    def fit(self, x: pd.DataFrame, y: np.ndarray) -> Outcome: ...

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Expected outcome per row: a mean, or a probability for a 0/1 outcome."""
        ...


class AteEstimator(Protocol):
    def estimate(self, nuisances: Nuisances) -> Effect:
        """Average effect for the rows in `nuisances.data`."""
        ...


class CateLearner(Protocol):
    def fit(self, nuisances: Nuisances) -> CateLearner:
        """Learn from the training rows in `nuisances.data`."""
        ...

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Expected effect of treatment per row, in units of the outcome."""
        ...


class Metric(Protocol):
    def __call__(self, ranking: Ranking) -> float | None:
        """Quality of an effect ranking on held-out rows; None when it does not apply."""
        ...
