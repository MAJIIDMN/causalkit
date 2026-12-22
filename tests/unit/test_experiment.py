import numpy as np
import pytest
from scipy import stats

from causalkit.core.effects import contrast
from causalkit.core.registry import EXPERIMENTS
from causalkit.experiment import relative_lift, srm_check


def test_contrast_matches_scipy_welch():
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(0, 1, 40), rng.normal(0.5, 3, 25)]
    t = np.r_[np.zeros(40, int), np.ones(25, int)]
    welch = stats.ttest_ind(y[t == 1], y[t == 0], equal_var=False)
    effect = contrast(y, t)
    assert effect.p_value == pytest.approx(welch.pvalue)
    assert effect.interval == pytest.approx(tuple(welch.confidence_interval()))


def test_weighted_contrast_uses_weighted_means():
    y = np.array([1.0, 3.0, 10.0, 20.0])
    t = np.array([0, 0, 1, 1])
    effect = contrast(y, t, np.array([3.0, 1.0, 1.0, 1.0]))
    assert effect.control_mean == pytest.approx(1.5)
    assert effect.estimate == pytest.approx(13.5)


def test_srm_flags_a_split_that_chance_does_not_explain():
    assert not srm_check(5_050, 4_950, 0.5)["mismatch"]
    assert srm_check(5_300, 4_700, 0.5)["mismatch"]
    assert not srm_check(9_000, 1_000, 0.9)["mismatch"]


def test_analysis_covers_the_known_effect(sim):
    data = sim(n=20_000, outcome="binary", effect=0.04, seed=3)
    result = EXPERIMENTS.create({"impl": "diff_in_means"}).analyse(data)
    low, high = result["ci"]
    assert low < data.true_ate < high
    lift = result["relative_lift"]
    assert lift["estimate"] == pytest.approx(result["difference"] / result["control"]["mean"])
    assert lift["ci"][0] < lift["estimate"] < lift["ci"][1]
    assert not result["srm"]["mismatch"]


def test_relative_lift_is_left_out_when_the_control_mean_is_near_zero():
    rng = np.random.default_rng(0)
    assert relative_lift(rng.normal(1, 1, 50), rng.normal(0, 1, 50)) is None
