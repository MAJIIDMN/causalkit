import numpy as np
import pytest

from causalkit.config import CostModel, specs
from causalkit.core.registry import POLICIES, StageSpec
from causalkit.metrics import Ranking
from causalkit.policy import policy_table, policy_value

COSTS = CostModel(cost_per_contact=1, value_per_outcome=10)
EFFECTS = np.array([0.3, -0.2, 0.05, 0.2])


def choose(impl, **params):
    return POLICIES.create({"impl": impl, **params}).choose(EFFECTS, COSTS).tolist()


def test_rules_pick_the_expected_rows():
    assert choose("treat_none") == [0, 0, 0, 0]
    assert choose("treat_all") == [1, 1, 1, 1]
    assert choose("random", share=0.5) == [0.5] * 4
    assert choose("top_k", share=0.5) == [1, 0, 0, 1]
    assert choose("profit") == [1, 0, 0, 1]


def test_profit_by_hand():
    """Two chosen rows per arm: treated mean 1, control mean 0.5, so 0.5 extra per contact."""
    ranking = Ranking(
        score=np.arange(6.0),
        y=np.array([1.0, 1.0, 1.0, 0.0, 9.0, 9.0]),
        t=np.array([1, 1, 0, 0, 1, 0]),
        true_effect=np.array([0.5, 0.5, 0.5, 0.5, 0, 0]),
    )
    value = policy_value(np.array([1.0, 1, 1, 1, 0, 0]), ranking, COSTS)
    assert value["contacts"] == 4
    assert value["effect_per_contact"] == pytest.approx(0.5)
    assert value["profit"] == pytest.approx(4 * (0.5 * 10 - 1))
    assert value["roi"] == pytest.approx(4)
    assert value["true_profit"] == pytest.approx(16)


def test_contacting_nobody_earns_nothing_and_has_no_roi():
    ranking = Ranking(EFFECTS, np.arange(4.0), np.array([0, 1, 0, 1]))
    value = policy_value(np.zeros(4), ranking, COSTS)
    assert value["profit"] == 0 and value["roi"] is None


def test_a_choice_without_both_arms_has_no_estimate():
    ranking = Ranking(EFFECTS, np.arange(4.0), np.array([1, 1, 0, 0]))
    assert policy_value(np.array([1.0, 1, 0, 0]), ranking, COSTS)["profit"] is None


def test_targeting_beats_everybody_and_random_when_effects_differ(sim):
    data = sim(n=20_000, effect=0.1, heterogeneity=0.5)
    ranking = Ranking(data.true_effect, data.y, data.t, true_effect=data.true_effect)
    table = policy_table(
        [*specs("treat_all", "profit"), StageSpec(impl="random", share=0.4)],
        {"oracle": ranking, "again": ranking},
        COSTS,
    )
    assert [(r["policy"], r["learner"]) for r in table] == [
        ("treat_all", None),
        ("profit", "oracle"),
        ("profit", "again"),
        ("random(share=0.4)", None),
    ]
    everyone, targeted, _, random = table
    assert targeted["profit"] > everyone["profit"] and targeted["profit"] > random["profit"]
    assert random["profit"] == pytest.approx(0.4 * everyone["profit"])
    for row in table:
        assert row["profit_ci"][0] < row["true_profit"] < row["profit_ci"][1]
