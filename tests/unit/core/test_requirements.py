"""The user's requirements on transformation properties (``operations.requires``).

A required property must be declared by a registered package schema, and its
value must pass that schema's type (strictly). ``unmet`` lists every
transformation that does not meet the requirements, including those whose
package does not declare the property at all, and the ``operations`` block is
refused at load when one does.
"""

from typing import Any, Literal

from kcai_data_sampling_core.api.transformation import Transformation
from kcai_data_sampling_core.models.interfaces import SamplingInterfaceConfig
from kcai_data_sampling_core.models.requirements import RequirementsConfig
from pydantic import BaseModel, ConfigDict, ValidationError
import pytest


class _Vocabulary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_consistent: bool


class _Consistent(Transformation):
    algorithm = "consistent"
    Properties = _Vocabulary
    properties = {"window_consistent": True}


class _Inconsistent(Transformation):
    algorithm = "inconsistent"
    Properties = _Vocabulary
    properties = {"window_consistent": False}


class _Silent(Transformation):
    algorithm = "silent"


class _Modal(Transformation):
    """Window-consistent only in ``series`` mode."""

    algorithm = "modal"
    Properties = _Vocabulary
    properties = {"window_consistent": False}

    @classmethod
    def property_values(cls, params):
        return {"window_consistent": params.get("mode") == "series"}


class _ModalConfig(BaseModel):
    """A parameter with a fixed set of choices, and one without."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["configured"] = "configured"
    mode: Literal["window", "series", "other"] = "window"
    level: float = 0.0


class _Configured(_Modal):
    """``_Modal`` with a config schema: its ``mode`` choices can be tried."""

    algorithm = "configured"
    Config = _ModalConfig


def test_an_empty_block_requires_nothing() -> None:
    """No property listed: nothing is required."""
    assert RequirementsConfig().properties == {}


def test_a_registered_property_is_accepted() -> None:
    """``window_consistent`` is declared by the time-series package schema."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    assert requirements.properties == {"window_consistent": True}


def test_an_unknown_property_is_refused_with_the_registered_ones() -> None:
    """A typo fails at config load, listing what the packages declare."""
    with pytest.raises(ValidationError, match=r"unknown property 'continuity'.*window_consistent"):
        RequirementsConfig.model_validate({"properties": {"continuity": True}})


def test_a_value_of_the_wrong_type_is_refused() -> None:
    """The value is checked strictly against the property's type."""
    with pytest.raises(ValidationError, match="property 'window_consistent': invalid required value 'true'"):
        RequirementsConfig.model_validate({"properties": {"window_consistent": "true"}})


def test_unmet_names_each_failing_transformation_and_why() -> None:
    """A wrong value and a missing declaration both fail; a match passes."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    unmet = requirements.unmet([("a", _Consistent, {}), ("b", _Inconsistent, {}), ("c", _Silent, {})])
    assert unmet == [
        "b (inconsistent): window_consistent is False, required True",
        "c (silent): does not declare 'window_consistent'",
    ]


def test_unmet_uses_each_transformation_parameters() -> None:
    """The same algorithm meets the requirement in one mode and not in the other."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    unmet = requirements.unmet([("w", _Modal, {"mode": "window"}), ("s", _Modal, {"mode": "series"})])
    assert unmet == ["w (modal): window_consistent is False, required True"]


def test_unmet_is_empty_without_requirements() -> None:
    """No required property: every transformation meets the requirements."""
    assert RequirementsConfig().unmet([("b", _Inconsistent, {}), ("c", _Silent, {})]) == []


def _operations(transformations: list[dict[str, Any]], requires: dict[str, Any] | None) -> dict[str, Any]:
    """A minimal ``operations`` block over real time-series transformations."""
    block: dict[str, Any] = {
        "outputs": {"path": "ledger/{selection}.parquet", "samples_dir": "samples/{selection}"},
        "transformations": transformations,
    }
    if requires is not None:
        block["requires"] = requires
    return block


def test_operations_meeting_the_requirements_load() -> None:
    """``level_shift`` is window-consistent: the requirement is met."""
    config = SamplingInterfaceConfig.model_validate(
        _operations([{"type": "level_shift", "offset": 1.0}], {"properties": {"window_consistent": True}})
    )
    assert config.requires is not None


def test_operations_not_meeting_the_requirements_are_refused() -> None:
    """Each failing transformation is named (by its name, else its type); the met one is not."""
    block = _operations(
        [
            {"type": "level_shift", "offset": 1.0},
            {"name": "ramp", "type": "drift", "slope": 0.1},
            {"type": "low_pass", "cutoff": 0.1},
        ],
        {"properties": {"window_consistent": True}},
    )
    with pytest.raises(ValidationError, match=r"do not meet operations\.requires") as refused:
        SamplingInterfaceConfig.model_validate(block)
    message = str(refused.value)
    assert "ramp (drift): window_consistent is False, required True" in message
    assert "low_pass (low_pass): window_consistent is False, required True" in message
    assert "level_shift" not in message


def test_operations_without_requirements_check_nothing() -> None:
    """No ``requires``: a transformation that is not window-consistent loads."""
    config = SamplingInterfaceConfig.model_validate(_operations([{"type": "drift", "slope": 0.1}], None))
    assert config.requires is None


def test_a_parameter_can_make_a_transformation_meet_the_requirements() -> None:
    """``drift`` meets ``window_consistent`` on the series clock, not on its own window's."""
    requires = {"properties": {"window_consistent": True}}
    SamplingInterfaceConfig.model_validate(_operations([{"type": "drift", "slope": 0.1, "clock": "series"}], requires))
    with pytest.raises(ValidationError, match="drift"):
        SamplingInterfaceConfig.model_validate(_operations([{"type": "drift", "slope": 0.1}], requires))


def test_unmet_suggests_the_parameter_change_that_meets_the_requirements() -> None:
    """Only the choice that meets the requirement is suggested, not the other one."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    assert requirements.unmet([("w", _Configured, {"mode": "window", "level": 0.0})]) == [
        "w (configured): window_consistent is False, required True; to meet it, set mode: 'series'"
    ]


def test_a_missing_parameter_takes_its_default_for_the_suggestion() -> None:
    """With ``mode`` left out, it is ``window``, and ``series`` is suggested."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    assert requirements.fixes(_Configured, {}) == ["mode: 'series'"]


def test_no_suggestion_without_a_config_or_a_choice_that_works() -> None:
    """No schema to read choices from, or no choice that meets it: the line stays as it is."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    assert requirements.fixes(_Modal, {"mode": "window"}) == []
    assert requirements.fixes(_Inconsistent, {}) == []


def test_the_refusal_says_how_to_make_drift_window_consistent() -> None:
    """A real algorithm: ``drift`` is told to use the series clock; ``low_pass`` gets no hint."""
    block = _operations(
        [{"name": "ramp", "type": "drift", "slope": 0.1}, {"type": "low_pass", "cutoff": 0.1}],
        {"properties": {"window_consistent": True}},
    )
    with pytest.raises(ValidationError) as refused:
        SamplingInterfaceConfig.model_validate(block)
    lines = refused.value.errors()[0]["msg"].splitlines()
    assert "  - ramp (drift): window_consistent is False, required True; to meet it, set clock: 'series'" in lines
    assert "  - low_pass (low_pass): window_consistent is False, required True" in lines
