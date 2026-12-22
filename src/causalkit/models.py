"""Propensity and outcome models: the two predictions the estimators are built on."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from causalkit.core.registry import OUTCOMES, PROPENSITY
from causalkit.core.schema import DataSchema


def linear_encoder(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Median-imputed, scaled numbers and one-hot categories."""
    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", scale, numeric), ("cat", onehot, categorical)])


def tree_encoder(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Numbers as they are (trees split on missing values) and integer category codes."""
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    return ColumnTransformer([("num", "passthrough", numeric), ("cat", codes, categorical)])


class Expectation:
    """E[y | x] from an sklearn pipeline: the predicted mean, or P(y=1) for a classifier."""

    def __init__(self, pipeline: Any, binary: bool):
        self.pipeline = pipeline
        self.binary = binary

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> Expectation:
        if self.binary and len(np.unique(y)) == 1:
            self.pipeline = DummyClassifier(strategy="constant", constant=y[0])
        self.pipeline.fit(x, y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if not self.binary:
            return self.pipeline.predict(x)
        chances = self.pipeline.predict_proba(x)
        classes = list(self.pipeline.classes_)
        return chances[:, classes.index(1)] if 1 in classes else np.zeros(len(x))


class BoostingParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_iter: int = Field(100, ge=1)
    learning_rate: float = Field(0.05, gt=0)
    max_leaf_nodes: int = Field(15, ge=2)
    min_samples_leaf: int = Field(40, ge=1)


def _linear(numeric: list[str], categorical: list[str], binary: bool):
    model = LogisticRegression(max_iter=1000) if binary else LinearRegression()
    return Expectation(make_pipeline(linear_encoder(numeric, categorical), model), binary)


def _boosting(
    p: BoostingParams, numeric: list[str], categorical: list[str], binary: bool, seed: int
):
    kind = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    # Columns come out of the encoder as numeric then categorical.
    is_category = [False] * len(numeric) + [True] * len(categorical)
    model = kind(
        **p.model_dump(),
        categorical_features=is_category if categorical else None,
        early_stopping=False,
        random_state=seed,
    )
    return Expectation(make_pipeline(tree_encoder(numeric, categorical), model), binary)


@OUTCOMES.register("linear")
def linear_outcome(params, numeric, categorical, binary, seed=0) -> Expectation:
    """Least squares, or logistic regression for a 0/1 outcome."""
    return _linear(numeric, categorical, binary)


@OUTCOMES.register("hgb", BoostingParams)
def hgb_outcome(params, numeric, categorical, binary, seed=0) -> Expectation:
    """Histogram gradient boosting; categories with at most 254 levels."""
    return _boosting(params, numeric, categorical, binary, seed)


class PropensityModel:
    """P(treated | x) from the covariates."""

    def __init__(self, model: Expectation, schema: DataSchema):
        self.model = model
        self.columns = schema.covariates

    def fit(self, frame: pd.DataFrame, t: np.ndarray) -> PropensityModel:
        self.model.fit(frame[self.columns], t)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict(frame[self.columns])


@PROPENSITY.register("logistic")
def logistic_propensity(params, schema: DataSchema, seed=0) -> PropensityModel:
    """Logistic regression on all covariates."""
    return PropensityModel(_linear(schema.numeric, schema.categorical, True), schema)


@PROPENSITY.register("hgb", BoostingParams)
def hgb_propensity(params, schema: DataSchema, seed=0) -> PropensityModel:
    """Histogram gradient boosting on all covariates."""
    model = _boosting(params, schema.numeric, schema.categorical, True, seed)
    return PropensityModel(model, schema)


class TreatedShare:
    def fit(self, frame: pd.DataFrame, t: np.ndarray) -> TreatedShare:
        self.share = float(t.mean())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.share)


@PROPENSITY.register("constant")
def constant_propensity(params, schema: DataSchema, seed=0) -> TreatedShare:
    """The treated share for every row: right for a simple randomised experiment only."""
    return TreatedShare()


class KnownPropensity:
    def __init__(self, column: str):
        self.column = column

    def fit(self, frame: pd.DataFrame, t: np.ndarray) -> KnownPropensity:
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self.column].to_numpy(dtype=float)


@PROPENSITY.register("known")
def known_propensity(params, schema: DataSchema, seed=0) -> KnownPropensity:
    """The column named by `schema.propensity`, for designs that set the probabilities."""
    if schema.propensity is None:
        raise ValueError("propensity 'known' needs `propensity:` in the schema")
    return KnownPropensity(schema.propensity)
