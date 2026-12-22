"""Column roles of a causal dataset, and the validated data every later stage works on."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    treatment: str = Field(description="1 = treated, 0 = control.")
    outcome: str = Field(description="Binary 0/1 or continuous.")
    numeric: list[str] = Field(default_factory=list)
    categorical: list[str] = Field(default_factory=list)
    id: str | None = None
    propensity: str | None = Field(None, description="Known P(treated), when the design sets it.")
    true_effect: str | None = Field(None, description="Per-row effect, for simulated data only.")

    @model_validator(mode="after")
    def _one_role_per_column(self) -> DataSchema:
        named = self.required
        dupes = sorted({c for c in named if named.count(c) > 1})
        if dupes:
            raise ValueError(f"schema gives these columns more than one role: {dupes}")
        if not self.covariates:
            raise ValueError("schema needs at least one numeric or categorical covariate")
        return self

    @property
    def covariates(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    @property
    def required(self) -> list[str]:
        roles = [self.treatment, self.outcome, self.id, self.propensity, self.true_effect]
        return [c for c in [*roles, *self.covariates] if c]


@dataclass(frozen=True)
class CausalData:
    """A validated frame with its schema. Build it with `causalkit.data.validate.validate`."""

    frame: pd.DataFrame
    schema: DataSchema

    def __len__(self) -> int:
        return len(self.frame)

    @cached_property
    def t(self) -> np.ndarray:
        return self.frame[self.schema.treatment].to_numpy(dtype=int)

    @cached_property
    def y(self) -> np.ndarray:
        return self.frame[self.schema.outcome].to_numpy(dtype=float)

    @cached_property
    def x(self) -> pd.DataFrame:
        return self.frame[self.schema.covariates]

    @cached_property
    def binary_outcome(self) -> bool:
        return bool(np.isin(self.y, (0.0, 1.0)).all())

    @cached_property
    def true_effect(self) -> np.ndarray | None:
        col = self.schema.true_effect
        return None if col is None else self.frame[col].to_numpy(dtype=float)

    @property
    def true_ate(self) -> float | None:
        return None if self.true_effect is None else float(self.true_effect.mean())

    def take(self, rows: np.ndarray) -> CausalData:
        """Rows by position, repeats allowed (bootstrap)."""
        return CausalData(self.frame.iloc[rows].reset_index(drop=True), self.schema)
