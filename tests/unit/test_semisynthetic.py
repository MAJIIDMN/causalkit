import numpy as np
import pytest

from causalkit.core.registry import StageSpec
from causalkit.data.load import load_data

BASE = {"impl": "simulator", "n": 20_000, "effect": 0.0}


def load(schema, **params):
    return load_data(
        StageSpec(impl="semi_synthetic", base=params.pop("base", BASE), **params), schema
    )


def test_covariates_stay_real_while_treatment_becomes_confounded(schema, sim):
    rct = sim(n=20_000, effect=0.0)
    data = load(schema, effect=0.3, confounding=1.0)
    assert data.x.equals(rct.x)
    naive = data.y[data.t == 1].mean() - data.y[data.t == 0].mean()
    assert data.true_ate == pytest.approx(0.3)
    assert naive > 0.6


def test_only_the_named_confounders_drive_treatment(schema):
    data = load(schema, effect=0.3, confounders=["x2"])
    e = data.frame["true_propensity"]
    assert abs(np.corrcoef(e, data.frame["x2"])[0, 1]) > 0.95
    assert abs(np.corrcoef(e, data.frame["x1"])[0, 1]) < 0.03


def test_binary_outcome_keeps_the_real_base_rate(schema, sim):
    base = BASE | {"outcome": "binary", "base_rate": 0.1}
    rct = sim(**{k: v for k, v in base.items() if k != "impl"})
    data = load(schema, base=base, effect=0.05)
    assert data.binary_outcome
    control_rate = (data.y - data.t * data.true_effect).mean()
    assert control_rate == pytest.approx(rct.y[rct.t == 0].mean(), abs=0.01)


def test_unknown_confounder_is_rejected(schema):
    with pytest.raises(ValueError, match="confounders must name covariates.*nope"):
        load(schema, effect=0.3, confounders=["nope"])
