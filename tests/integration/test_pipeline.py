import json

import pytest

from causalkit.config import deep_merge, load_config
from causalkit.pipeline import run
from causalkit.report import render_report, write_run

FAST = {"dataset": {"n": 1500}, "nuisance": {"folds": 2}, "uplift": {"bootstrap": 20}}


def config(name, **changes):
    return load_config(f"configs/{name}.yaml", deep_merge(FAST, changes))


@pytest.fixture(scope="module")
def full():
    cfg = config("uplift")
    return cfg, run(cfg)


def test_one_config_yields_every_section(full, tmp_path):
    cfg, mx = full
    text = write_run(mx, cfg, tmp_path / "out")
    for heading in [
        "## Experiment",
        "## Average effect",
        "## Overlap and balance",
        "## Uplift models",
        "## Targeting policy",
        "## Sensitivity",
    ]:
        assert heading in text
    assert json.loads((tmp_path / "out/metrics.json").read_text())["ate"]
    rerun = run(load_config(tmp_path / "out/config.yaml"))
    assert {**rerun, "seconds": 0} == {**mx, "seconds": 0}


def test_metrics_come_from_rows_the_learners_never_saw(full):
    _, mx = full
    assert mx["uplift"]["train_rows"] == mx["uplift"]["test_rows"] == 750
    assert sum(g["rows"] for g in mx["uplift"]["learners"][0]["gain"]) == 750


def test_a_broken_split_is_announced_before_any_number():
    mx = run(config("sim-rct", dataset={"treatment_rate": 0.3}), ["experiment"])
    text = render_report(mx)
    assert mx["experiment"]["srm"]["mismatch"]
    assert text.index("do not match the plan") < text.index("| treated mean")


def test_unweighted_rankings_on_confounded_data_carry_a_warning():
    observational = {"dataset": {"n": 6000}, "uplift": {"learners": ["t"], "metrics": ["qini"]}}
    plain = run(config("sim-observational", **observational), ["uplift"])
    assert "x1" in plain["uplift"]["imbalanced"]
    assert "Set `uplift.weighting: ipw`" in render_report(plain)
    weighting = deep_merge(observational, {"uplift": {"weighting": "ipw"}})
    weighted = run(config("sim-observational", **weighting), ["uplift"])
    assert "x1" not in weighted["uplift"]["imbalanced"]


def test_small_clean_experiments_raise_no_imbalance_alarm():
    """With 100 rows per arm, chance alone moves covariates past the 0.1 rule of thumb."""
    quick = {"learners": ["random"], "metrics": ["qini"], "bootstrap": 0}
    alarms = 0
    for seed in range(10):
        cfg = config("sim-rct", dataset={"n": 400, "seed": seed}, uplift=quick)
        alarms += bool(run(cfg, ["uplift"])["uplift"]["imbalanced"])
    assert alarms <= 1


def test_a_project_can_plug_in_its_own_estimator():
    cfg = config(
        "sim-observational", plugins=["tests.plugin_example"], ate=["naive", "trimmed_ipw"]
    )
    naive, trimmed = run(cfg, ["estimate"])["ate"]
    assert trimmed["estimator"] == "trimmed_ipw"
    assert abs(trimmed["bias"]) < abs(naive["bias"])


def test_real_data_without_a_truth_reports_no_bias(tmp_path):
    from causalkit.data.simulate import SimulatorParams, simulate

    path = tmp_path / "campaign.csv"
    simulate(SimulatorParams(n=800)).drop(columns=["true_effect"]).to_csv(path, index=False)
    cfg = config(
        "sim-rct", dataset={"impl": "csv", "path": str(path)}, schema={"true_effect": None}
    )
    text = render_report(run(cfg, ["estimate"]))
    assert "true average effect" not in text and "covers truth" not in text


def test_unknown_section_is_rejected():
    with pytest.raises(ValueError, match="unknown sections"):
        run(config("sim-rct"), ["everything"])
