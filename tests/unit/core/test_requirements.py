"""The user's requirements on transformation properties (``operations.requires``).

A required property must be declared by a registered package schema, and its
value must pass that schema's type (strictly). ``unmet`` lists every
transformation that does not meet the requirements, including those whose
package does not declare the property at all.
"""

from kcai_data_sampling_core.api.transformation import Transformation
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


def test_defaults_require_nothing_and_ask() -> None:
    """An empty block requires nothing; an unmet requirement asks by default."""
    requirements = RequirementsConfig()
    assert requirements.properties == {}
    assert requirements.on_unmet == "ask"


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
    with pytest.raises(ValidationError, match="property 'domain': invalid required value 'space'"):
        RequirementsConfig.model_validate({"properties": {"domain": "space"}})


def test_an_unknown_on_unmet_is_refused() -> None:
    """Only ask, refuse and continue are accepted."""
    with pytest.raises(ValidationError):
        RequirementsConfig.model_validate({"on_unmet": "ignore"})


def test_unmet_names_each_failing_transformation_and_why() -> None:
    """A wrong value and a missing declaration both fail; a match passes."""
    requirements = RequirementsConfig.model_validate({"properties": {"window_consistent": True}})
    unmet = requirements.unmet([("a", _Consistent), ("b", _Inconsistent), ("c", _Silent)])
    assert unmet == [
        "b (inconsistent): window_consistent is False, required True",
        "c (silent): does not declare 'window_consistent'",
    ]


def test_unmet_is_empty_without_requirements() -> None:
    """No required property: every transformation meets the requirements."""
    assert RequirementsConfig().unmet([("b", _Inconsistent), ("c", _Silent)]) == []
