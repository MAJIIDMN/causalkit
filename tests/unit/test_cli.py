from typer.testing import CliRunner

from causalkit.cli import app

runner = CliRunner()


def test_stages_lists_every_kind():
    result = runner.invoke(app, ["stages"])
    assert result.exit_code == 0, result.output
    for kind in ["dataset", "propensity", "outcome", "ate", "cate", "metric", "policy"]:
        assert f"{kind}:" in result.output


SMALL = ["-o", "dataset.n=600", "-o", "nuisance.folds=2", "-o", "uplift.bootstrap=0"]


def invoke(*args):
    return runner.invoke(app, [str(a) for a in args])


def test_commands_write_their_own_folder(tmp_path):
    for command, config, heading in [
        ("experiment", "sim-rct", "## Experiment"),
        ("estimate", "sim-observational", "## Overlap and balance"),
        ("sensitivity", "sim-observational", "## Sensitivity"),
        ("uplift", "uplift", "## Targeting policy"),
    ]:
        result = invoke(command, "-c", f"configs/{config}.yaml", *SMALL, "--out-dir", tmp_path)
        assert result.exit_code == 0, result.output
        assert heading in result.output
        files = {p.name for p in (tmp_path / config / command).iterdir()}
        assert files == {"report.md", "metrics.json", "config.yaml"}


def test_coverage_prints_one_row_per_estimator(tmp_path):
    result = invoke(
        "coverage",
        "-c",
        "configs/sim-observational.yaml",
        *SMALL,
        "--seeds",
        3,
        "--out-dir",
        tmp_path,
    )
    assert result.exit_code == 0, result.output
    for name in ["naive", "regression", "ipw", "aipw"]:
        assert f"| {name} |" in result.output
    assert (tmp_path / "sim-observational/coverage/coverage.json").exists()


def test_simulated_data_round_trips_through_csv(tmp_path):
    out = tmp_path / "sim.csv"
    result = invoke("data", "simulate", "-c", "configs/sim-rct.yaml", *SMALL, "--out", out)
    assert result.exit_code == 0, result.output
    assert "600 rows" in result.output and "true_effect" in result.output
    again = invoke(
        "experiment",
        "-c",
        "configs/sim-rct.yaml",
        "-o",
        f"dataset={{impl: csv, path: {out}}}",
        "--out-dir",
        tmp_path,
    )
    assert again.exit_code == 0, again.output


def test_user_mistakes_end_in_one_line(tmp_path):
    (tmp_path / "broken.yaml").write_text("name: [oops\n")
    for args in [
        ("estimate", "-c", tmp_path / "broken.yaml"),
        ("estimate", "-c", tmp_path / "missing.yaml"),
        ("estimate", "-c", "configs/sim-rct.yaml", "-o", "dataset.impl=nope"),
        ("estimate", "-c", "configs/sim-rct.yaml", "-o", "schema.outcome=nope"),
    ]:
        result = invoke(*args, "--out-dir", tmp_path)
        assert result.exit_code == 1
        assert "error:" in result.output and "Traceback" not in result.output
