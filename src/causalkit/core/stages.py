"""Stage contracts. Implementations register in `causalkit.core.registry` and are picked by name."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd

from causalkit.core.schema import CausalData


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
