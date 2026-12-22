import numpy as np
import pytest
from typer.testing import CliRunner

from causalkit.cli import app
from causalkit.power import detectable_effect, sample_size_means, sample_size_proportions


def test_textbook_sizes():
    # (1.95996 + 0.84162)^2 * 2 / 0.5^2 = 62.79
    assert sample_size_means(sd=1, effect=0.5) == (63, 63)
    # 7.8489 * (0.1 * 0.9 + 0.12 * 0.88) / 0.02^2 = 3838.1
    assert sample_size_proportions(0.10, 0.02) == (3839, 3839)


def test_detectable_effect_inverts_the_sample_size():
    size = sample_size_means(sd=2, effect=0.1, treated_share=0.3)
    assert detectable_effect(2, size.treated, size.control) == pytest.approx(0.1, rel=1e-3)


def test_the_promised_power_shows_up_in_simulation():
    size = sample_size_proportions(0.2, 0.05)
    rng = np.random.default_rng(0)
    p1 = rng.binomial(size.treated, 0.25, 4000) / size.treated
    p0 = rng.binomial(size.control, 0.20, 4000) / size.control
    se = np.sqrt(p1 * (1 - p1) / size.treated + p0 * (1 - p0) / size.control)
    assert (np.abs(p1 - p0) / se > 1.96).mean() == pytest.approx(0.8, abs=0.02)


@pytest.mark.parametrize("bad", [(0.99, 0.05), (0.1, 0.0), (0.0, 0.1)])
def test_impossible_requests_are_rejected(bad):
    with pytest.raises(ValueError):
        sample_size_proportions(*bad)


def test_cli_needs_exactly_one_outcome_type():
    run = CliRunner().invoke
    assert (
        "treated 3839, control 3839"
        in run(app, ["power", "--baseline", "0.1", "--effect", "0.02"]).output
    )
    assert run(app, ["power", "--effect", "0.02"]).exit_code == 2
    assert run(app, ["power", "--effect", "1", "--sd", "1", "--baseline", "0.1"]).exit_code == 2
