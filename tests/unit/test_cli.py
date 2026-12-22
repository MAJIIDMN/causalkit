from typer.testing import CliRunner

from causalkit.cli import app

runner = CliRunner()


def test_stages_lists_every_kind():
    result = runner.invoke(app, ["stages"])
    assert result.exit_code == 0, result.output
    for kind in ["dataset", "propensity", "outcome", "ate", "cate", "metric", "policy"]:
        assert f"{kind}:" in result.output
