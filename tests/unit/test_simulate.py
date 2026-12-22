import numpy as np
import pytest


def naive(data) -> float:
    return data.y[data.t == 1].mean() - data.y[data.t == 0].mean()


def test_same_seed_same_rows(sim):
    a, b, c = sim(n=200, seed=1), sim(n=200, seed=1), sim(n=200, seed=2)
    assert a.frame.equals(b.frame)
    assert not a.frame.equals(c.frame)


def test_effect_and_heterogeneity_are_the_mean_and_sd_of_the_true_effect(sim):
    data = sim(n=50_000, effect=0.5, heterogeneity=0.8)
    assert data.true_effect.mean() == pytest.approx(0.5, abs=0.02)
    assert data.true_effect.std() == pytest.approx(0.8, abs=0.02)


def test_without_confounding_the_naive_difference_is_right(sim):
    assert naive(sim(n=50_000, effect=0.5)) == pytest.approx(0.5, abs=0.04)


def test_confounding_biases_the_naive_difference_and_keeps_the_treated_share(sim):
    data = sim(n=50_000, effect=0.5, confounding=1.0, treatment_rate=0.3)
    assert naive(data) > 1.0
    assert data.t.mean() == pytest.approx(0.3, abs=0.01)


def test_hidden_confounding_biases_too_without_a_visible_column(sim):
    data = sim(n=50_000, effect=0.5, hidden_confounding=0.8)
    assert naive(data) > 0.8
    assert abs(np.corrcoef(data.frame["x1"], data.t)[0, 1]) < 0.02


def test_true_effect_matches_the_generated_binary_outcomes(sim):
    data = sim(n=100_000, outcome="binary", effect=0.05, heterogeneity=0.1)
    assert data.binary_outcome
    assert naive(data) == pytest.approx(data.true_ate, abs=0.01)
    top = data.true_effect > np.quantile(data.true_effect, 0.8)
    observed = data.y[top & (data.t == 1)].mean() - data.y[top & (data.t == 0)].mean()
    assert observed == pytest.approx(data.true_effect[top].mean(), abs=0.02)
