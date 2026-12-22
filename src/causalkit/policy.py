"""Policy stage: who to treat given predicted effects and costs, and what that earns."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from causalkit.config import CostModel
from causalkit.core.effects import contrast
from causalkit.core.registry import POLICIES
from causalkit.metrics import Ranking


class ShareParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    share: float = Field(0.3, gt=0, le=1, description="Share of rows to treat.")


class SameChance:
    """Treats every row with one probability, whatever its predicted effect."""

    uses_effects = False

    def __init__(self, share: float):
        self.share = share

    def choose(self, effects: np.ndarray, costs: CostModel) -> np.ndarray:
        return np.full(len(effects), self.share)


@POLICIES.register("treat_none")
def treat_none(params) -> SameChance:
    """Contact nobody."""
    return SameChance(0.0)


@POLICIES.register("treat_all")
def treat_all(params) -> SameChance:
    """Contact everybody."""
    return SameChance(1.0)


@POLICIES.register("random", ShareParams)
def random_policy(params: ShareParams) -> SameChance:
    """Contact a random share: what the same budget earns without a model."""
    return SameChance(params.share)


class TopK:
    uses_effects = True

    def __init__(self, share: float):
        self.share = share

    def choose(self, effects: np.ndarray, costs: CostModel) -> np.ndarray:
        chosen = np.zeros(len(effects))
        chosen[np.argsort(-effects, kind="stable")[: int(len(effects) * self.share)]] = 1.0
        return chosen


@POLICIES.register("top_k", ShareParams)
def top_k(params: ShareParams) -> TopK:
    """Contact the share with the highest predicted effects: for a fixed budget."""
    return TopK(params.share)


class Profit:
    uses_effects = True

    def choose(self, effects: np.ndarray, costs: CostModel) -> np.ndarray:
        return (effects * costs.value_per_outcome > costs.cost_per_contact).astype(float)


@POLICIES.register("profit")
def profit(params) -> Profit:
    """Contact whoever's predicted effect is worth more than the contact costs."""
    return Profit()


def policy_value(chance: np.ndarray, ranking: Ranking, costs: CostModel) -> dict[str, Any]:
    """Incremental profit of treating each row with probability `chance`, against treating nobody.

    Measured on what happened to the chosen rows in both arms, not on the model's own predictions.
    The interval holds the chosen share fixed.
    """
    n = len(chance)
    contacts = float(chance.sum())
    out: dict[str, Any] = {"rows": n, "contacts": contacts, "share": contacts / n}
    if ranking.true_effect is not None:
        gain = float(chance @ ranking.true_effect)
        out["true_profit"] = gain * costs.value_per_outcome - contacts * costs.cost_per_contact
    nothing = {"effect_per_contact": None, "profit": None, "profit_ci": None, "roi": None}
    if contacts == 0:
        return out | nothing | {"profit": 0.0, "profit_ci": [0.0, 0.0]}
    rows = np.flatnonzero(chance > 0)
    y, t = ranking.y[rows], ranking.t[rows]
    if min(t.sum(), (1 - t).sum()) < 2:
        return out | nothing
    base = np.ones(n) if ranking.weights is None else ranking.weights
    effect = contrast(y, t, (base * chance)[rows])

    def earned(per_contact: float) -> float:
        return contacts * (per_contact * costs.value_per_outcome - costs.cost_per_contact)

    spent = contacts * costs.cost_per_contact
    return out | {
        "effect_per_contact": effect.estimate,
        "profit": earned(effect.estimate),
        "profit_ci": [earned(bound) for bound in effect.interval],
        "roi": earned(effect.estimate) / spent if spent else None,
    }


def policy_table(rules, rankings: dict[str, Ranking], costs: CostModel) -> list[dict[str, Any]]:
    """One row per rule, and per learner for the rules that read predicted effects."""
    rows = []
    for spec in rules:
        rule = POLICIES.create(spec)
        for learner, ranking in rankings.items():
            value = policy_value(rule.choose(ranking.score, costs), ranking, costs)
            rows.append(
                {"policy": spec.label, "learner": learner if rule.uses_effects else None} | value
            )
            if not rule.uses_effects:
                break
    return rows
