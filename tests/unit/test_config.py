import pytest
from pydantic import ValidationError

from causalkit.config import AnalysisConfig, deep_merge, load_config, parse_overrides

BASE = {
    "name": "demo",
    "dataset": {"impl": "csv", "path": "x.csv"},
    "schema": {"treatment": "t", "outcome": "y", "numeric": ["a"]},
}


def test_stage_lists_accept_bare_names_and_params():
    config = AnalysisConfig.model_validate(BASE | {"ate": ["naive", {"impl": "ipw", "ci": "boot"}]})
    assert [s.label for s in config.ate] == ["naive", "ipw(ci=boot)"]


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError, match="propensty"):
        AnalysisConfig.model_validate(BASE | {"propensty": "logistic"})


def test_two_entries_cannot_share_a_label():
    with pytest.raises(ValidationError, match="same name twice"):
        AnalysisConfig.model_validate(BASE | {"ate": ["naive", "naive"]})
    with pytest.raises(ValidationError, match="same name twice"):
        AnalysisConfig.model_validate(BASE | {"uplift": {"learners": ["t", "t"]}})
    with pytest.raises(ValidationError, match="same name twice"):
        costs = {"cost_per_contact": 1, "value_per_outcome": 2}
        policy = {"costs": costs, "rules": ["top_k", "top_k"]}
        AnalysisConfig.model_validate(BASE | {"policy": policy})


@pytest.mark.parametrize("name", ["../up", "a/b", "", ".."])
def test_name_cannot_leave_the_output_folder(name):
    with pytest.raises(ValidationError, match="name"):
        AnalysisConfig.model_validate(BASE | {"name": name})


def test_missing_plugin_is_reported():
    with pytest.raises(ValidationError, match="Cannot import plugin 'no_such_module'"):
        AnalysisConfig.model_validate(BASE | {"plugins": ["no_such_module"]})


def test_overrides_parse_yaml_values():
    assert parse_overrides(["a.b=1", "a.c=[x, y]"]) == {"a": {"b": 1, "c": ["x", "y"]}}
    with pytest.raises(ValueError, match="key.path=value"):
        parse_overrides(["oops"])


def test_swapping_an_impl_drops_the_old_params():
    base = {"dataset": {"impl": "csv", "path": "x.csv"}, "seed": 1}
    merged = deep_merge(base, {"dataset": {"impl": "simulator", "n": 10}})
    assert merged == {"dataset": {"impl": "simulator", "n": 10}, "seed": 1}
    assert deep_merge(base, {"dataset": {"path": "y.csv"}})["dataset"]["path"] == "y.csv"


def test_extends_merges_one_level(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "name: base\nseed: 3\ndataset: {impl: csv, path: x.csv}\n"
        "schema: {treatment: t, outcome: y, numeric: [a]}\n"
    )
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nname: child\n")
    (tmp_path / "grandchild.yaml").write_text("extends: child.yaml\nname: grandchild\n")
    config = load_config(tmp_path / "child.yaml", {"nuisance": {"folds": 3}})
    assert (config.name, config.seed, config.nuisance.folds) == ("child", 3, 3)
    with pytest.raises(ValueError, match="one level"):
        load_config(tmp_path / "grandchild.yaml")
