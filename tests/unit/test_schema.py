import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from causalkit.core.schema import DataSchema
from causalkit.data.validate import SchemaError, validate

SCHEMA = DataSchema(treatment="t", outcome="y", numeric=["age"], categorical=["city"])


def frame(**changes) -> pd.DataFrame:
    base = {
        "t": [0, 1, 0, 1],
        "y": [1.0, 2.0, 3.0, 4.0],
        "age": [20, 30, None, 50],
        "city": ["a", None, "b", "a"],
    }
    return pd.DataFrame(base | changes)


def test_valid_frame_exposes_the_roles():
    data = validate(frame(), SCHEMA)
    assert data.t.tolist() == [0, 1, 0, 1]
    assert data.y.tolist() == [1, 2, 3, 4]
    assert list(data.x.columns) == ["age", "city"]
    assert data.x["city"].tolist() == ["a", "__missing__", "b", "a"]
    assert not data.binary_outcome
    assert data.true_ate is None


def test_a_column_cannot_be_both_covariate_and_outcome():
    with pytest.raises(ValidationError, match="more than one role.*'y'"):
        DataSchema(treatment="t", outcome="y", numeric=["y"])


def test_undeclared_columns_never_reach_the_covariates():
    data = validate(frame(post_treatment=[1, 2, 3, 4]), SCHEMA)
    assert "post_treatment" not in data.frame


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"t": ["mens", "none", "mens", "none"]}, "non-numeric"),
        ({"t": [0, 1, 2, 1]}, "must be 0/1"),
        ({"t": [0, 0, 0, 0]}, "at least 2 rows"),
        ({"y": [1, None, 2, 3]}, "null values"),
        ({"y": [1, np.inf, 2, 3]}, "infinite"),
        ({"y": [1, 1, 1, 1]}, "constant"),
        ({"age": [None] * 4}, "no values"),
    ],
)
def test_bad_data_is_named(changes, message):
    with pytest.raises(SchemaError, match=message):
        validate(frame(**changes), SCHEMA)


def test_every_problem_is_listed_at_once():
    with pytest.raises(SchemaError, match="null values.*non-numeric"):
        validate(frame(y=[1, None, 2, 3], age=["x", 1, 2, 3]), SCHEMA)


def test_missing_columns_are_listed():
    with pytest.raises(SchemaError, match="city"):
        validate(frame().drop(columns="city"), SCHEMA)


def test_known_propensity_must_leave_both_arms_possible():
    schema = SCHEMA.model_copy(update={"propensity": "e"})
    with pytest.raises(SchemaError, match="strictly between"):
        validate(frame(e=[0.5, 1.0, 0.5, 0.5]), schema)
