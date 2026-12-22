import pytest
from pydantic import BaseModel

from causalkit.core.registry import Registry, StageSpec


class Params(BaseModel):
    size: int = 1


def make_registry() -> Registry:
    reg: Registry = Registry("thing")

    @reg.register("box", Params)
    def box(params: Params, **deps):
        """A box."""
        return ("box", params.size, deps)

    return reg


def test_create_validates_params_and_passes_deps():
    reg = make_registry()
    assert reg.create({"impl": "box", "size": 3}, owner="me") == ("box", 3, {"owner": "me"})
    assert reg.describe("box") == "A box."


def test_unknown_impl_and_params_are_rejected():
    reg = make_registry()
    with pytest.raises(KeyError, match="Unknown thing 'nope'"):
        reg.create(StageSpec(impl="nope"))
    with pytest.raises(ValueError, match="unknown params"):
        reg.create({"impl": "box", "colour": "red"})


def test_a_name_registers_once():
    with pytest.raises(ValueError, match="already registered"):
        make_registry_twice()


def make_registry_twice():
    reg = make_registry()
    reg.register("box")


def test_label_shows_params_and_nested_specs():
    assert StageSpec(impl="t").label == "t"
    assert StageSpec(impl="t", model={"impl": "hgb"}).label == "t(model=hgb)"
