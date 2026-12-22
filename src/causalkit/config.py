"""Analysis configuration, loaded from YAML.

Relative paths inside a config (dataset file, output dir) resolve against the working directory, so
`make` targets and the CLI behave the same from the repo root.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from causalkit.core.registry import StageSpec
from causalkit.core.schema import DataSchema


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _spec(value: Any) -> Any:
    return {"impl": value} if isinstance(value, str) else value


def _spec_list(items: Any) -> Any:
    return [_spec(i) for i in items] if isinstance(items, list) else items


Spec = Annotated[StageSpec, BeforeValidator(_spec)]
SpecList = Annotated[list[StageSpec], BeforeValidator(_spec_list)]


def specs(*names: str) -> list[StageSpec]:
    return [StageSpec(impl=n) for n in names]


class NuisanceConfig(_Strict):
    """Models of who gets treated and of the outcome, shared by every estimator that needs them."""

    propensity: Spec = StageSpec(impl="logistic")
    outcome: Spec = StageSpec(impl="linear")
    folds: int = Field(5, ge=2, le=20, description="Cross-fitting folds.")
    clip: float = Field(0.01, gt=0, lt=0.5, description="Propensities are kept in [clip, 1-clip].")


class UpliftConfig(_Strict):
    test_size: float = Field(0.5, gt=0, lt=1, description="Held-out share for metrics and policy.")
    learners: SpecList = Field(default_factory=lambda: specs("random", "s", "t", "x", "dr"))
    metrics: SpecList = Field(default_factory=lambda: specs("qini", "auuc", "uplift_at_k", "pehe"))
    weighting: Literal["none", "ipw"] = Field(
        "none", description="none for randomised data; ipw reweights observational rows."
    )
    bootstrap: int = Field(200, ge=0, description="Resamples for 95% intervals; 0 turns them off.")


class CostModel(_Strict):
    cost_per_contact: float = Field(ge=0)
    value_per_outcome: float = Field(gt=0, description="Money earned per unit of outcome.")


class PolicyConfig(_Strict):
    costs: CostModel
    rules: SpecList = Field(
        default_factory=lambda: specs("treat_none", "treat_all", "random", "top_k", "profit")
    )


class AnalysisConfig(_Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$", description="Also the run folder.")
    description: str = ""
    seed: int = 0
    plugins: list[str] = Field(
        default_factory=list,
        description="Modules imported first, so project-specific stages can register themselves.",
    )
    dataset: Spec
    data_schema: DataSchema = Field(alias="schema")
    experiment: Spec = StageSpec(impl="diff_in_means")
    nuisance: NuisanceConfig = NuisanceConfig()
    ate: SpecList = Field(default_factory=lambda: specs("naive", "regression", "ipw", "aipw"))
    uplift: UpliftConfig = UpliftConfig()
    policy: PolicyConfig | None = None
    sensitivity: SpecList = Field(default_factory=lambda: specs("e_value", "omitted_variable"))
    output_dir: Path = Path("runs")

    @field_validator("plugins")
    @classmethod
    def _import_plugins(cls, modules: list[str]) -> list[str]:
        for module in modules:
            try:
                importlib.import_module(module)
            except ImportError as e:
                raise ValueError(f"Cannot import plugin {module!r}: {e}") from e
        return modules

    @field_validator("ate", "sensitivity")
    @classmethod
    def _distinct(cls, items: list[StageSpec]) -> list[StageSpec]:
        return _distinct_labels(items)

    @field_validator("uplift")
    @classmethod
    def _distinct_uplift(cls, uplift: UpliftConfig) -> UpliftConfig:
        _distinct_labels(uplift.learners)
        _distinct_labels(uplift.metrics)
        return uplift


def _distinct_labels(items: list[StageSpec]) -> list[StageSpec]:
    labels = [s.label for s in items]
    dupes = sorted({x for x in labels if labels.count(x) > 1})
    if dupes:
        raise ValueError(f"these would report under the same name twice: {dupes}")
    if not items:
        raise ValueError("list at least one implementation")
    return items


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """`a.b=1` -> {"a": {"b": 1}}. Values are parsed as YAML."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must look like key.path=value")
        dotted, raw = item.split("=", 1)
        node = out
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    return out


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """A mapping that names a different `impl` replaces its parent, so old params do not leak."""
    merged = dict(base)
    for key, value in extra.items():
        current = merged.get(key)
        both = isinstance(value, dict) and isinstance(current, dict)
        if both and value.get("impl", current.get("impl")) == current.get("impl"):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _read(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a YAML mapping")
    return data


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> AnalysisConfig:
    """Load YAML; `extends: other.yaml` (relative to this file, one level) is merged underneath."""
    path = Path(path)
    data = _read(path)
    parent = data.pop("extends", None)
    if parent:
        base = _read(path.parent / parent)
        if "extends" in base:
            raise ValueError(f"{parent} itself has `extends`; only one level is supported")
        data = deep_merge(base, data)
    return AnalysisConfig.model_validate(deep_merge(data, overrides or {}))
