"""Check a frame against its declared schema and coerce column types."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causalkit.core.schema import CausalData, DataSchema


class SchemaError(ValueError):
    """The data does not match the declared schema. The message lists every problem found."""


def _numbers(frame: pd.DataFrame, col: str, problems: list[str], nulls_ok: bool) -> pd.Series:
    values = pd.to_numeric(frame[col], errors="coerce").astype(float)
    text = int((values.isna() & frame[col].notna()).sum())
    if text:
        problems.append(f"column {col!r} has {text} non-numeric values")
    if np.isinf(values).any():
        problems.append(f"column {col!r} has infinite values")
    nulls = int(frame[col].isna().sum())
    if nulls and not nulls_ok:
        problems.append(f"column {col!r} has {nulls} null values")
    return values


def validate(frame: pd.DataFrame, schema: DataSchema) -> CausalData:
    """Missing covariates are allowed (models impute them); every other role must be complete."""
    missing = [c for c in schema.required if c not in frame.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    problems: list[str] = []
    out = frame[schema.required].reset_index(drop=True)

    treatment = _numbers(out, schema.treatment, problems, nulls_ok=False)
    arms = set(treatment.dropna().unique())
    if not arms <= {0.0, 1.0}:
        problems.append(
            f"treatment {schema.treatment!r} must be 0/1, found {sorted(arms)[:5]}; "
            "pick two arms with `arms:` on the csv dataset"
        )
    elif treatment.notna().all():
        sizes = {arm: int((treatment == arm).sum()) for arm in (0, 1)}
        if min(sizes.values()) < 2:
            problems.append(f"each arm needs at least 2 rows, found {sizes}")
        out[schema.treatment] = treatment.astype(int)

    out[schema.outcome] = _numbers(out, schema.outcome, problems, nulls_ok=False)
    if out[schema.outcome].nunique() == 1:
        problems.append(f"outcome {schema.outcome!r} is constant")
    for col in schema.numeric:
        out[col] = _numbers(out, col, problems, nulls_ok=True)
        if out[col].isna().all():
            problems.append(f"numeric column {col!r} has no values")
    if schema.true_effect:
        out[schema.true_effect] = _numbers(out, schema.true_effect, problems, nulls_ok=False)
    if schema.propensity:
        e = _numbers(out, schema.propensity, problems, nulls_ok=False)
        if ((e <= 0) | (e >= 1)).any():
            problems.append(f"propensity {schema.propensity!r} must be strictly between 0 and 1")
        out[schema.propensity] = e
    for col in schema.categorical:
        out[col] = out[col].astype("string").fillna("__missing__").astype(object)

    if problems:
        raise SchemaError("; ".join(problems))
    return CausalData(out, schema)
