import numpy as np
import pytest

from causalkit.config import NuisanceConfig
from causalkit.core.registry import CATE
from causalkit.nuisance import Nuisances

HGB = {"impl": "hgb", "max_iter": 60, "min_samples_leaf": 100}


def fit_predict(learner, train, test, **nuisance) -> np.ndarray:
    config = NuisanceConfig(folds=2, **nuisance)
    return CATE.create(learner).fit(Nuisances(train, config)).predict(test.x)


def pehe(predicted, data) -> float:
    return float(np.sqrt(np.mean((predicted - data.true_effect) ** 2)))


@pytest.mark.parametrize("impl", ["t", "x", "dr"])
def test_learners_recover_a_linear_effect_under_confounding(sim, impl):
    train = sim(n=4000, effect=0.5, heterogeneity=1.0, confounding=0.8, seed=0)
    test = sim(n=2000, effect=0.5, heterogeneity=1.0, confounding=0.8, seed=1)
    predicted = fit_predict({"impl": impl}, train, test)
    assert pehe(predicted, test) < 0.25
    assert predicted.mean() == pytest.approx(test.true_ate, abs=0.15)


def test_s_learner_needs_a_model_with_interactions(sim):
    train = sim(n=4000, heterogeneity=1.0, seed=0)
    test = sim(n=2000, heterogeneity=1.0, seed=1)
    assert np.ptp(fit_predict({"impl": "s"}, train, test)) == pytest.approx(0, abs=1e-9)
    boosted = fit_predict({"impl": "s", "model": HGB}, train, test)
    assert np.corrcoef(boosted, test.true_effect)[0, 1] > 0.7


def test_random_baseline_keeps_the_average_and_has_no_signal(sim):
    train, test = sim(n=4000, heterogeneity=1.0, seed=0), sim(n=4000, heterogeneity=1.0, seed=1)
    predicted = fit_predict({"impl": "random"}, train, test)
    assert len(np.unique(predicted)) == len(test)
    assert abs(np.corrcoef(predicted, test.true_effect)[0, 1]) < 0.05
    assert pehe(predicted, test) == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("impl", ["s", "t", "x", "dr"])
def test_learners_handle_binary_outcomes(sim, impl):
    params = dict(outcome="binary", effect=0.05, heterogeneity=0.15)
    train, test = sim(n=6000, seed=0, **params), sim(n=3000, seed=1, **params)
    predicted = fit_predict({"impl": impl, "model": HGB}, train, test)
    assert np.corrcoef(predicted, test.true_effect)[0, 1] > 0.5


def test_x_learner_beats_t_learner_when_few_rows_are_treated(sim):
    """The setting the X-learner was designed for: a simple effect on a complex outcome."""
    params = dict(effect=0.5, treatment_rate=0.08, nonlinearity=1.0)
    train, test = sim(n=6000, seed=0, **params), sim(n=3000, seed=1, **params)
    t, x = (fit_predict({"impl": impl, "model": HGB}, train, test) for impl in ("t", "x"))
    assert pehe(x, test) < 0.8 * pehe(t, test)
