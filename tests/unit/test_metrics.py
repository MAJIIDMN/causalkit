import numpy as np
import pytest

from causalkit.core.registry import METRICS
from causalkit.metrics import Ranking, bootstrap_intervals, gain_table

# Best to worst: treated 1, control 0, treated 1, control 1, treated 0, control 0.
SMALL = Ranking(
    score=np.array([6.0, 5, 4, 3, 2, 1]),
    y=np.array([1.0, 0, 1, 1, 0, 0]),
    t=np.array([1, 0, 1, 0, 1, 0]),
)


def value(ranking, impl, **params):
    return METRICS.create({"impl": impl, **params})(ranking)


def test_qini_by_hand():
    """Y_t - Y_c * N_t / N_c after each row: 1, 1, 2, 2 - 1*2/2, 2 - 1*3/2, 2 - 1*3/3."""
    assert SMALL.qini_curve.value * 6 == pytest.approx([0, 1, 1, 2, 1, 0.5, 1])
    # Trapezoids: (0.5 + 1 + 1.5 + 1.5 + 0.75 + 0.75) / 36, minus the triangle (1/6) / 2.
    assert value(SMALL, "qini") == pytest.approx(6 / 36 - 1 / 12)


def test_gain_curve_by_hand():
    """(Y_t / N_t - Y_c / N_c) * share after each row."""
    expected = [0, 1 / 6, 2 / 6, 3 / 6, (1 - 1 / 2) * 4 / 6, (2 / 3 - 1 / 2) * 5 / 6, 1 / 3]
    assert SMALL.gain_curve.value == pytest.approx(expected)


def test_normalized_qini_matches_scikit_uplift():
    """Expected values from sklift.metrics.qini_auc_score (0.7.1) on the same arrays."""
    assert value(SMALL, "qini_normalized") == pytest.approx(0.46153846153846156)
    rng = np.random.default_rng(0)
    y, t, score = rng.integers(0, 2, 200), rng.integers(0, 2, 200), rng.integers(0, 20, 200)
    ranking = Ranking(score.astype(float), y.astype(float), t)
    assert value(ranking, "qini_normalized") == pytest.approx(-0.08947137767537483)


def test_constant_scores_carry_no_ranking():
    flat = Ranking(np.zeros(6), SMALL.y, SMALL.t)
    assert value(flat, "qini") == 0
    assert value(flat, "auuc") == pytest.approx((2 / 3 - 1 / 3) / 2)


def test_constant_weights_change_nothing():
    weighted = Ranking(SMALL.score, SMALL.y, SMALL.t, weights=np.where(SMALL.t == 1, 4.0, 1.5))
    for impl in ("qini", "auuc"):
        assert value(weighted, impl) == pytest.approx(value(SMALL, impl))


def test_the_true_effect_ranks_better_than_noise(sim):
    data = sim(n=10_000, effect=0.2, heterogeneity=1.0)
    noise = np.random.default_rng(1).random(len(data))
    good, bad = (Ranking(s, data.y, data.t) for s in (data.true_effect, noise))
    metrics = {"qini": METRICS.create({"impl": "qini"})}
    assert bootstrap_intervals(metrics, good, 50)["qini"][0] > 0
    low, high = bootstrap_intervals(metrics, bad, 50)["qini"]
    assert low < 0 < high
    assert value(good, "uplift_at_k", k=0.2) == pytest.approx(1.6, abs=0.2)


def test_weights_undo_selection_in_the_ranking_metrics(sim):
    """Ranking by x1, the main confounder, looks good unless the rows are weighted."""
    data = sim(n=40_000, effect=0.5, confounding=1.0)
    e = data.frame["true_propensity"].to_numpy()
    w = np.where(data.t == 1, 1 / e, 1 / (1 - e))
    x1 = data.frame["x1"].to_numpy()
    plain = value(Ranking(x1, data.y, data.t), "uplift_at_k")
    weighted = value(Ranking(x1, data.y, data.t, w), "uplift_at_k")
    assert plain > 0.8
    assert weighted == pytest.approx(0.5, abs=0.1)


def test_metrics_that_do_not_apply_return_none(sim):
    assert value(SMALL, "pehe") is None
    data = sim(n=100)
    assert value(Ranking(data.y, data.y, data.t), "qini_normalized") is None


def test_pehe_is_the_rmse_against_the_truth():
    ranking = Ranking(np.array([1.0, 2.0]), np.zeros(2), np.array([0, 1]), true_effect=np.ones(2))
    assert value(ranking, "pehe") == pytest.approx(np.sqrt(0.5))


def test_gain_table_splits_the_ranking_in_order(sim):
    data = sim(n=5000, heterogeneity=1.0)
    table = gain_table(Ranking(data.true_effect, data.y, data.t))
    assert [row["rows"] for row in table] == [500] * 10
    assert table[0]["observed"] > 1.5 > table[-1]["observed"] + 1.5
    everyone = data.y[data.t == 1].mean() - data.y[data.t == 0].mean()
    assert table[-1]["observed_so_far"] == pytest.approx(everyone)
