"""From a dataset spec to validated data."""

from __future__ import annotations

from causalkit.core.registry import DATASETS, StageSpec
from causalkit.core.schema import CausalData, DataSchema
from causalkit.data.validate import validate


def load_data(spec: StageSpec, schema: DataSchema) -> CausalData:
    return validate(DATASETS.create(spec, schema=schema).load(), schema)
