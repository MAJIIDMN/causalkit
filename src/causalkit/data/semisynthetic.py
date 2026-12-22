"""Real covariates, simulated assignment and outcome: selection bias with the truth still known."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from causalkit.core.registry import DATASETS, StageSpec
from causalkit.core.schema import DataSchema
from causalkit.data.simulate import treatment_probability
from causalkit.data.validate import validate


class SemiSyntheticParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base: dict[str, Any] = Field(description="Dataset spec of a real randomised experiment.")
    confounders: list[str] | None = Field(
        None, description="Covariates that drive treatment and outcome; default all of them."
    )
    modifiers: list[str] | None = Field(
        None, description="Covariates the effect varies with; default all of them."
    )
    confounding: float = Field(1.0, ge=0, description="Log-odds of treatment per SD of prognosis.")
    treatment_rate: float = Field(0.5, gt=0, lt=1)
    effect: float = Field(description="Average effect; in probability units for a 0/1 outcome.")
    heterogeneity: float = Field(0.0, ge=0, description="SD of the effect across rows.")
    seed: int = 0


def _encoder(schema: DataSchema, columns: list[str]) -> ColumnTransformer:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer(
        [
            ("num", numeric, [c for c in schema.numeric if c in columns]),
            (
                "cat",
                OneHotEncoder(sparse_output=False),
                [c for c in schema.categorical if c in columns],
            ),
        ]
    )


def _standardise(values: np.ndarray) -> np.ndarray:
    sd = values.std()
    return (values - values.mean()) / sd if sd > 0 else np.zeros_like(values)


class SemiSynthetic:
    """The outcome without treatment is learned from the experiment's control arm.

    Treatment then favours rows with a high predicted outcome, as when a campaign goes to the best
    customers. Treatment and outcome columns are overwritten; `true_propensity` and `true_effect`
    are added.
    """

    def __init__(self, params: SemiSyntheticParams, schema: DataSchema):
        self.params = params
        # The base file cannot hold the columns this class creates.
        self.schema = schema.model_copy(update={"true_effect": None, "propensity": None})
        for role in ("confounders", "modifiers"):
            chosen = getattr(params, role)
            unknown = sorted(set(chosen or []) - set(schema.covariates))
            if unknown or chosen == []:
                raise ValueError(f"semi_synthetic {role} must name covariates, got {unknown}")

    def load(self) -> pd.DataFrame:
        p, schema = self.params, self.schema
        rng = np.random.default_rng(p.seed)
        base = validate(DATASETS.create(StageSpec(**p.base), schema=schema).load(), schema)
        control = base.t == 0

        z = _encoder(schema, p.confounders or schema.covariates).fit_transform(base.x)
        if base.binary_outcome:
            model = LogisticRegression(max_iter=1000).fit(z[control], base.y[control])
            baseline = model.predict_proba(z)[:, 1]
            prognosis = logit(np.clip(baseline, 1e-6, 1 - 1e-6))
        else:
            baseline = prognosis = LinearRegression().fit(z[control], base.y[control]).predict(z)
        propensity = treatment_probability(_standardise(prognosis), p.confounding, p.treatment_rate)
        treatment = (rng.random(len(base)) < propensity).astype(int)

        m = _encoder(schema, p.modifiers or schema.covariates).fit_transform(base.x)
        effect = p.effect + p.heterogeneity * _standardise(m @ rng.normal(size=m.shape[1]))
        if base.binary_outcome:
            treated = np.clip(baseline + effect, 0, 1)
            effect = treated - baseline
            chance = np.where(treatment == 1, treated, baseline)
            outcome = (rng.random(len(base)) < chance).astype(int)
        else:
            residuals = base.y[control] - baseline[control]
            outcome = baseline + treatment * effect + rng.choice(residuals, len(base))

        return base.frame.assign(
            **{schema.treatment: treatment, schema.outcome: outcome},
            true_propensity=propensity,
            true_effect=effect,
        )


@DATASETS.register("semi_synthetic", SemiSyntheticParams)
def semi_synthetic(params: SemiSyntheticParams, schema: DataSchema) -> SemiSynthetic:
    """Covariates of a real experiment with confounded treatment and a known effect."""
    return SemiSynthetic(params, schema)
