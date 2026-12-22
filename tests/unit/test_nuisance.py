import numpy as np
import pytest

from causalkit.config import NuisanceConfig
from causalkit.core.schema import CausalData
from causalkit.nuisance import Nuisances
from causalkit.overlap import effective_sample_size, overlap_report


@pytest.mark.parametrize("impl", ["logistic", "hgb"])
def test_propensity_models_recover_the_true_probabilities(sim, impl):
    data = sim(n=8000, confounding=1.0)
    e = Nuisances(data, NuisanceConfig(propensity=impl)).propensity
    truth = data.frame["true_propensity"].to_numpy()
    assert np.corrcoef(e, truth)[0, 1] > 0.95
    assert np.abs(e - truth).mean() < 0.05


def test_known_and_constant_propensities(sim):
    data = sim(n=500, confounding=1.0)
    known = Nuisances(data, NuisanceConfig(propensity="known", clip=0.001)).propensity
    assert known == pytest.approx(data.frame["true_propensity"].to_numpy())
    constant = Nuisances(data, NuisanceConfig(propensity="constant")).propensity
    assert constant == pytest.approx(data.t.mean(), abs=0.01)


def test_known_propensity_needs_a_declared_column(sim):
    data = sim(n=100)
    schema = data.schema.model_copy(update={"propensity": None})
    with pytest.raises(ValueError, match="needs `propensity:`"):
        _ = Nuisances(CausalData(data.frame, schema), NuisanceConfig(propensity="known")).propensity


@pytest.mark.parametrize("impl", ["linear", "hgb"])
def test_outcome_predictions_differ_by_the_effect(sim, impl):
    data = sim(n=6000, effect=1.0, confounding=0.8)
    mu0, mu1 = Nuisances(data, NuisanceConfig(outcome=impl)).outcomes
    assert (mu1 - mu0).mean() == pytest.approx(1.0, abs=0.1)


def test_predictions_for_a_row_do_not_use_its_own_outcome(sim):
    """Changing one outcome must leave that row's own prediction untouched."""
    data = sim(n=200, seed=5)
    before = Nuisances(data, NuisanceConfig(folds=2)).outcomes
    changed = data.frame.copy()
    changed.loc[7, "outcome"] = 1000.0
    after = Nuisances(CausalData(changed, data.schema), NuisanceConfig(folds=2)).outcomes
    assert after[0][7] == before[0][7] and after[1][7] == before[1][7]
    assert not np.allclose(after[data.t[7]], before[data.t[7]])


def test_an_arm_smaller_than_the_folds_is_refused(sim):
    data = sim(n=50, treatment_rate=0.5)
    few = np.r_[np.flatnonzero(data.t == 0), np.flatnonzero(data.t == 1)[:3]]
    with pytest.raises(ValueError, match="one has 3"):
        Nuisances(data.take(few), NuisanceConfig(folds=5))


def test_weighting_restores_balance_and_costs_sample_size(sim):
    data = sim(n=8000, confounding=1.0)
    report = overlap_report(Nuisances(data, NuisanceConfig()))
    x1 = next(r for r in report["balance"] if r["covariate"] == "x1")
    assert abs(x1["raw"]) > 0.5
    assert abs(x1["weighted"]) < 0.1
    assert {"segment=a", "x5"} <= {r["covariate"] for r in report["balance"]}
    assert sum(b["control"] + b["treated"] for b in report["histogram"]) == len(data)
    for arm in report["effective_sample_size"].values():
        assert arm["effective"] < 0.9 * arm["rows"]


def test_effective_sample_size_of_equal_and_extreme_weights():
    assert effective_sample_size(np.full(10, 3.0)) == pytest.approx(10)
    assert effective_sample_size(np.array([1.0, 0.0, 0.0])) == pytest.approx(1)
