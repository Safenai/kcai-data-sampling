"""The properties a transformation declares, validated against its package's schema.

Core defines the mechanism only: a datatype package sets the ``Properties``
schema, its algorithms set the ``properties`` values, and
``declared_properties`` validates them without any configuration. The validated
properties are frozen on every output row, outside the output id.
"""

from dataclasses import replace
from typing import Literal

from kcai_data_sampling_core.api.output import Output, output_identity
from kcai_data_sampling_core.api.transformation import Transformation
import numpy as np
from pydantic import BaseModel, ConfigDict
import pytest


class _Vocabulary(BaseModel):
    """A package vocabulary: one required property, one with a default."""

    model_config = ConfigDict(extra="forbid")

    consistent: bool
    domain: Literal["time", "frequency"] = "time"


class _PackageBase(Transformation):
    """The base a datatype package would give its algorithms."""

    Properties = _Vocabulary


def test_no_schema_and_no_properties_is_empty() -> None:
    """An algorithm whose package requires nothing declares nothing."""

    class Plain(Transformation):
        algorithm = "plain"

    assert Plain.declared_properties() == {}


def test_properties_without_schema_are_refused() -> None:
    """Values with no schema to validate them are refused."""

    class Loose(Transformation):
        algorithm = "loose"
        properties = {"consistent": True}

    with pytest.raises(ValueError, match="no `Properties` schema"):
        Loose.declared_properties()


def test_valid_properties_are_returned_with_defaults() -> None:
    """Valid values come back as the schema dumps them, defaults filled."""

    class Good(_PackageBase):
        algorithm = "good"
        properties = {"consistent": True}

    assert Good.declared_properties() == {"consistent": True, "domain": "time"}


def test_missing_required_property_is_refused() -> None:
    """A property the schema requires cannot be left out."""

    class Missing(_PackageBase):
        algorithm = "missing"
        properties = {"domain": "frequency"}

    with pytest.raises(ValueError, match="missing: invalid properties"):
        Missing.declared_properties()


def test_unknown_property_is_refused() -> None:
    """A property outside the package vocabulary is refused, naming it."""

    class Unknown(_PackageBase):
        algorithm = "unknown"
        properties = {"consistent": True, "colour": "red"}

    with pytest.raises(ValueError, match=r"unknown properties \['colour'\]"):
        Unknown.declared_properties()


def test_wrong_value_is_refused() -> None:
    """A value outside the property's type is refused."""

    class Wrong(_PackageBase):
        algorithm = "wrong"
        properties = {"consistent": True, "domain": "space"}

    with pytest.raises(ValueError, match="wrong: invalid properties"):
        Wrong.declared_properties()


def test_describe_carries_the_validated_properties() -> None:
    """The declaration every output row carries includes the properties."""

    class Good(_PackageBase):
        algorithm = "good"
        properties = {"consistent": False, "domain": "frequency"}

    assert Good().describe()["properties"] == {"consistent": False, "domain": "frequency"}


def test_properties_are_on_the_row_but_not_in_the_id() -> None:
    """Two outputs differing only by their properties share one id.

    The row still carries the properties, and the id stays re-derivable from
    the full row.
    """
    plain = Output(
        x=np.zeros(3),
        parent_id="p",
        algorithm="a",
        family="procedural",
        arity="unary",
        reversible=False,
        properties={},
        params={},
        seed=None,
        tool_model=None,
        target_model=None,
    )
    declared = replace(plain, properties={"consistent": True})
    assert declared.id == plain.id
    assert declared.row()["properties"] == {"consistent": True}
    assert output_identity(declared.row()) == declared.id
