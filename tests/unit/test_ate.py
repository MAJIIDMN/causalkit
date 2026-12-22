import numpy as np
import pytest

from causalkit.ate import estimate_effects
from causalkit.config import AnalysisConfig, NuisanceConfig, specs
from causalkit.core.registry import StageSpec
from causalkit.coverage import coverage
from causalkit.nuisance import Nuisances

ADJUSTED = ["regression", "ipw", "aipw"]


def config(schema, ate, nuisance=None, **dataset) -> AnalysisConfig:
    return AnalysisConfig(
        name="test",
        dataset=StageSpec(impl="simulator", **dataset),
        schema=schema,
        ate=specs(*ate),
        # Three folds instead of five: 40% fewer fits, same estimators.
        nuisance=nuisance or NuisanceConfig(folds=3),
    )


@pytest.fixture(scope="module")
def confounded(schema):
    """50 seeds of confounded data with a varying effect."""
    setup = config(
        schema,
        ["naive", *ADJUSTED],
        n=1000,
        effect=0.5,
        heterogeneity=0.3,
        confounding=0.8,
    )
    return {row["estimator"]: row for row in coverage(setup, seeds=50)}


@pytest.mark.parametrize("name", ADJUSTED)
def test_adjusted_intervals_cover_the_truth(confounded, name):
    assert confounded[name]["coverage"] >= 0.9


@pytest.mark.parametrize("name", ADJUSTED)
def test_adjustment_removes_most_of_the_naive_bias(confounded, name):
    assert confounded["naive"]["bias"] > 0.5
    assert confounded["naive"]["coverage"] < 0.1
    assert abs(confounded[name]["bias"]) < 0.1 * confounded["naive"]["bias"]


def test_every_estimator_covers_the_truth_in_an_experiment(schema):
    setup = config(schema, ["naive", *ADJUSTED], n=600, effect=0.5, heterogeneity=0.3)
    rows = coverage(setup, seeds=50)
    assert all(row["coverage"] >= 0.9 for row in rows), rows
    width = {row["estimator"]: row["mean_ci_width"] for row in rows}
    assert width["aipw"] < 0.9 * width["naive"]


def test_aipw_survives_a_wrong_outcome_model_and_regression_does_not(schema):
    """The outcome depends on x1 squared, which the linear outcome model cannot express.

    The treated share is uneven because at 0.5 the errors of the two arms cancel by symmetry.
    """
    setup = config(
        schema,
        ["regression", "aipw"],
        n=2000,
        effect=0.5,
        confounding=1.0,
        nonlinearity=1.0,
        treatment_rate=0.25,
    )
    rows = {row["estimator"]: row for row in coverage(setup, seeds=30)}
    assert abs(rows["aipw"]["bias"]) < 0.1
    assert abs(rows["regression"]["bias"]) > 2 * abs(rows["aipw"]["bias"])


def test_aipw_survives_a_wrong_propensity_model(schema):
    setup = config(
        schema,
        ["ipw", "aipw"],
        nuisance=NuisanceConfig(propensity="constant", folds=3),
        n=1000,
        effect=0.5,
        confounding=1.0,
    )
    rows = {row["estimator"]: row for row in coverage(setup, seeds=30)}
    assert rows["ipw"]["bias"] > 0.5
    assert abs(rows["aipw"]["bias"]) < 0.05


def test_bootstrap_interval_agrees_with_the_influence_function(sim):
    nuisances = Nuisances(sim(n=1500, effect=0.5, confounding=0.5), NuisanceConfig(folds=2))
    wanted = [StageSpec(impl="aipw"), StageSpec(impl="aipw", ci="bootstrap", resamples=60)]
    plain, boot = estimate_effects(wanted, nuisances).values()
    assert boot.estimate == plain.estimate
    assert boot.se == pytest.approx(plain.se, rel=0.35)
    assert boot.interval[0] < boot.estimate < boot.interval[1]


def test_binary_outcomes_are_estimated_on_the_probability_scale(sim):
    data = sim(n=8000, outcome="binary", effect=0.08, confounding=0.8, seed=1)
    effects = estimate_effects(specs(*ADJUSTED), Nuisances(data, NuisanceConfig()))
    for effect in effects.values():
        assert effect.estimate == pytest.approx(data.true_ate, abs=0.03)
        assert 0 < effect.control_mean < 1


def test_regression_refuses_more_coefficients_than_rows(sim):
    data = sim(n=50)
    small = np.r_[np.flatnonzero(data.t == 0)[:6], np.flatnonzero(data.t == 1)[:6]]
    nuisances = Nuisances(data.take(small), NuisanceConfig(folds=2))
    with pytest.raises(ValueError, match="rows for"):
        estimate_effects(specs("regression"), nuisances)


def test_coverage_needs_a_truth_and_a_seed(schema):
    blind = schema.model_copy(update={"true_effect": None})
    with pytest.raises(ValueError, match="true_effect"):
        coverage(config(blind, ["naive"], n=100), seeds=2)
