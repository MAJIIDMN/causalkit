"""CATE stage: meta-learners that turn outcome models into an effect per row."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from causalkit.config import Spec
from causalkit.core.registry import CATE
from causalkit.nuisance import Nuisances


class OneModelParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Spec | None = Field(None, description="Outcome model; default `nuisance.outcome`.")


class TwoStageParams(OneModelParams):
    effect_model: Spec | None = Field(
        None, description="Regression of the imputed effects; default the same as `model`."
    )


class RandomLearner:
    def fit(self, nuisances: Nuisances) -> RandomLearner:
        y, t = nuisances.data.y, nuisances.data.t
        self.average = float(y[t == 1].mean() - y[t == 0].mean())
        self.seed = nuisances.seed
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        noise = np.random.default_rng(self.seed).random(len(x))
        return self.average + 1e-6 * max(1.0, abs(self.average)) * noise


@CATE.register("random")
def random_learner(params) -> RandomLearner:
    """Baseline: the average difference for everyone, in random order."""
    return RandomLearner()


class SLearner:
    COLUMN = "__treatment__"

    def __init__(self, params: OneModelParams):
        self.params = params

    def fit(self, nuisances: Nuisances) -> SLearner:
        data = nuisances.data
        self.model = nuisances.outcome_model(self.params.model, extra=[self.COLUMN])
        self.model.fit(data.x.assign(**{self.COLUMN: data.t.astype(float)}), data.y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        without, treated = (
            self.model.predict(x.assign(**{self.COLUMN: arm})) for arm in (0.0, 1.0)
        )
        return treated - without


@CATE.register("s", OneModelParams)
def s_learner(params: OneModelParams) -> SLearner:
    """One outcome model with treatment as a feature; a linear one gives everybody one effect."""
    return SLearner(params)


class TLearner:
    def __init__(self, params: OneModelParams):
        self.params = params

    def fit(self, nuisances: Nuisances) -> TLearner:
        data = nuisances.data
        self.without, self.treated = (
            nuisances.outcome_model(self.params.model).fit(
                data.x[data.t == arm], data.y[data.t == arm]
            )
            for arm in (0, 1)
        )
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.treated.predict(x) - self.without.predict(x)


@CATE.register("t", OneModelParams)
def t_learner(params: OneModelParams) -> TLearner:
    """One outcome model per arm; the effect is their difference."""
    return TLearner(params)


class XLearner:
    """Kuenzel et al. (2019): impute each row's effect with the other arm's model, then smooth."""

    def __init__(self, params: TwoStageParams):
        self.params = params

    def fit(self, nuisances: Nuisances) -> XLearner:
        data, p = nuisances.data, self.params
        outcomes = TLearner(p).fit(nuisances)
        treated = data.t == 1
        x1, x0 = data.x[treated], data.x[~treated]
        second = p.effect_model or p.model
        self.from_treated = nuisances.outcome_model(second, binary=False).fit(
            x1, data.y[treated] - outcomes.without.predict(x1)
        )
        self.from_control = nuisances.outcome_model(second, binary=False).fit(
            x0, outcomes.treated.predict(x0) - data.y[~treated]
        )
        # Only a blending weight: any value in [0, 1] is valid, so `x` alone is enough here.
        self.weight = nuisances.outcome_model(p.model, binary=True).fit(data.x, data.t)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        # Where few rows are treated, the control rows' imputed effects lean on a weak treated
        # model, so the weight goes to the treated rows' estimates.
        g = self.weight.predict(x)
        return g * self.from_control.predict(x) + (1 - g) * self.from_treated.predict(x)


@CATE.register("x", TwoStageParams)
def x_learner(params: TwoStageParams) -> XLearner:
    """Effects imputed across arms, then regressed; made for unequal arm sizes."""
    return XLearner(params)


class DRLearner:
    """Kennedy (2023): regress the cross-fitted doubly robust scores on the covariates."""

    def __init__(self, params: TwoStageParams):
        self.params = params

    def fit(self, nuisances: Nuisances) -> DRLearner:
        p = self.params
        if p.model is not None:
            nuisances = nuisances.with_outcome(p.model)
        y0, y1 = nuisances.doubly_robust
        self.model = nuisances.outcome_model(p.effect_model, binary=False)
        self.model.fit(nuisances.data.x, y1 - y0)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.model.predict(x)


@CATE.register("dr", TwoStageParams)
def dr_learner(params: TwoStageParams) -> DRLearner:
    """Doubly robust scores regressed on the covariates; corrects for confounding."""
    return DRLearner(params)
