"""Stage contracts. Implementations register in `causalkit.core.registry` and are picked by name."""

from __future__ import annotations

from typing import Any, Protocol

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
