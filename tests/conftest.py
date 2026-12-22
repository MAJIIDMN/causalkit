import pytest

from causalkit.core.registry import StageSpec
from causalkit.core.schema import CausalData, DataSchema
from causalkit.data.load import load_data

SCHEMA = DataSchema(
    treatment="treatment",
    outcome="outcome",
    numeric=["x1", "x2", "x3", "x4", "x5"],
    categorical=["segment"],
    propensity="true_propensity",
    true_effect="true_effect",
)


@pytest.fixture(scope="session")
def schema() -> DataSchema:
    return SCHEMA


@pytest.fixture(scope="session")
def sim():
    """Simulated, validated data for the given simulator params."""

    def make(**params) -> CausalData:
        return load_data(StageSpec(impl="simulator", **params), SCHEMA)

    return make
