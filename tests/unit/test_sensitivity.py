"""Published numbers: VanderWeele and Ding (2017) for E-values, and the Darfur example of
Cinelli and Hazlett (2020) as shipped with the R package sensemakr."""

import numpy as np
import pytest

from causalkit.core.effects import Effect
from causalkit.core.registry import SENSITIVITY
from causalkit.core.schema import CausalData
from causalkit.sensitivity import (
    adjusted_estimate,
    benchmark_bounds,
    e_value,
    robustness_value,
)

DARFUR = {"estimate": 0.09731582, "se": 0.02325654, "dof": 783}


def test_e_values_of_smoking_and_lung_cancer():
    assert e_value(10.73, 8.02, 14.36) == pytest.approx((20.95, 15.52), abs=0.01)


def test_e_value_of_a_protective_effect_uses_the_upper_limit():
    assert e_value(0.80, 0.71, 0.91) == pytest.approx((1.81, 1.43), abs=0.01)


def test_an_interval_with_no_effect_needs_no_confounder():
    assert e_value(1.2, 0.9, 1.6)[1] == 1.0


def test_darfur_robustness_values():
    t = DARFUR["estimate"] / DARFUR["se"]
    assert robustness_value(t, 783) == pytest.approx(0.139, abs=0.0005)
    assert robustness_value(t, 783, alpha=0.05) == pytest.approx(0.076, abs=0.0005)


def test_robustness_value_is_zero_for_an_insignificant_estimate():
    assert robustness_value(1.0, 500, alpha=0.05) == 0


def test_a_confounder_at_the_robustness_value_removes_the_estimate():
    rv = robustness_value(DARFUR["estimate"] / DARFUR["se"], 783)
    assert adjusted_estimate(**DARFUR, r2_treatment=rv, r2_outcome=rv) == pytest.approx(0, abs=1e-9)
    negative = DARFUR | {"estimate": -DARFUR["estimate"]}
    assert adjusted_estimate(**negative, r2_treatment=0.01, r2_outcome=0.1) < 0


def test_darfur_adjusted_estimate_for_a_confounder_like_female():
    adjusted = adjusted_estimate(**DARFUR, r2_treatment=0.00916, r2_outcome=0.1246)
    assert adjusted == pytest.approx(0.0752, abs=0.0002)


def test_an_impossible_benchmark_is_left_out():
    assert benchmark_bounds(0.4, 0.2, times=3) is None
    assert benchmark_bounds(0.5, 0.2, times=2) is None


def test_true_hidden_confounder_is_flagged_by_the_benchmark(sim):
    """x1 is hidden from the analysis; x2 is almost as strong and stands in as the benchmark."""
    data = sim(n=20_000, effect=0.1, confounding=1.0)
    schema = data.schema.model_copy(update={"numeric": ["x2", "x3", "x4", "x5"]})
    result = SENSITIVITY.create({"impl": "omitted_variable"}).assess(
        CausalData(data.frame, schema), {}
    )
    assert result["estimate"] > 0.5
    assert result["benchmarks"][0]["covariate"] == "x2"
    one, three = (b["adjusted"] for b in result["benchmarks"][:2])
    assert three < 0.1 < one < result["estimate"]


def test_regression_estimate_matches_the_effect_without_hidden_confounding(sim):
    data = sim(n=20_000, effect=0.5, confounding=1.0)
    result = SENSITIVITY.create({"impl": "omitted_variable"}).assess(data, {})
    assert result["estimate"] == pytest.approx(0.5, abs=0.05)
    grid = np.array([row["adjusted"] for row in result["grid"]])
    assert (np.diff(grid, axis=0) < 0).all() and (np.diff(grid, axis=1) < 0).all()


def test_e_value_stage_on_both_outcome_types(sim):
    stage = SENSITIVITY.create({"impl": "e_value"})
    binary = sim(n=500, outcome="binary")
    result = stage.assess(binary, {"aipw": Effect(0.1, 0.02, control_mean=0.1)})
    assert result["risk_ratio"] == pytest.approx(2.0)
    assert result["e_value"] == pytest.approx(2 + np.sqrt(2))
    continuous = sim(n=500)
    sd = np.sqrt(np.mean([continuous.y[continuous.t == a].var(ddof=1) for a in (0, 1)]))
    result = stage.assess(continuous, {"aipw": Effect(sd, 0.1 * sd, control_mean=0.0)})
    assert result["risk_ratio"] == pytest.approx(np.exp(0.91))
    assert result["risk_ratio_ci"][0] == pytest.approx(np.exp(0.91 - 0.178))


def test_e_value_is_left_out_without_a_positive_control_risk(sim):
    stage = SENSITIVITY.create({"impl": "e_value"})
    result = stage.assess(sim(n=500, outcome="binary"), {"aipw": Effect(0.02, 0.01, -0.001)})
    assert result["e_value"] is None


def test_e_value_needs_a_known_estimator_label(sim):
    stage = SENSITIVITY.create({"impl": "e_value", "estimator": "nope"})
    with pytest.raises(ValueError, match="nope"):
        stage.assess(sim(n=100), {"aipw": Effect(1, 1, 1)})
