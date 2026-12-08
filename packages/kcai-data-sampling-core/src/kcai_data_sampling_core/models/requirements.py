"""What the user requires of the transformations, checked before anything runs.

The user states required property values (``requires.properties``) in the
``operations`` block; each configured transformation's properties
(:meth:`Transformation.properties_for`, for its own parameters) either meet
them or not. Core
carries no vocabulary: a required property is valid when at least one
registered package schema (``Transformation.Properties``) declares it, and its
value must pass that schema's field type.

A requirement is not negotiable: a configuration with a transformation that
does not meet it is refused at load (``SamplingInterfaceConfig``), naming each
such transformation and why. Without a requirement, nothing is checked.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from kcai_data_sampling_core.api.transformation import Transformation


def _registered_property_fields() -> dict[str, list[Any]]:
    """Map every property name of the registered schemas to its field types.

    Returns:
        Property name → the annotations it has in the registered
        ``Properties`` schemas (one per schema declaring it).
    """
    from kcai_data_sampling_core.utils.registry import get_transformations_registry

    schemas = {cls.Properties for cls in get_transformations_registry().values() if cls.Properties is not None}
    fields: dict[str, list[Any]] = {}
    for schema in schemas:
        for name, field in schema.model_fields.items():
            fields.setdefault(name, []).append(field.annotation)
    return fields


class RequirementsConfig(BaseModel):
    """The property values the user requires of every transformation.

    Attributes:
        properties: Required property name → value. Each name must be declared
            by a registered package schema, and each value must pass its type
            (strictly: ``"true"`` is not ``true``).
    """

    model_config = ConfigDict(extra="forbid")

    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Required property name → value, checked against each transformation's declared properties.",
    )

    @field_validator("properties")
    @classmethod
    def _known_properties(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Refuse a property no registered schema declares, or a value of the wrong type.

        Args:
            value: The required properties, as written in the config.

        Returns:
            The required properties, unchanged.

        Raises:
            ValueError: If a property is unknown to every registered schema,
                or its value fails the type every schema gives it.
        """
        known = _registered_property_fields()
        for name, required in value.items():
            if name not in known:
                raise ValueError(f"unknown property {name!r}; registered properties: {sorted(known)}")
            errors = []
            for annotation in known[name]:
                try:
                    TypeAdapter(annotation).validate_python(required, strict=True)
                    break
                except ValidationError as exc:
                    errors.append(str(exc))
            else:
                raise ValueError(f"property {name!r}: invalid required value {required!r}: {'; '.join(errors)}")
        return value

    def unmet(self, transformations: list[tuple[str, type[Transformation], dict[str, Any]]]) -> list[str]:
        """List the transformations that do not meet the required properties.

        A transformation whose package does not declare a required property
        cannot guarantee it, so it does not meet it.

        Args:
            transformations: ``(name, algorithm class, parameters)`` per
                configured transformation, in config order; the properties
                are the ones the algorithm gives for those parameters.

        Returns:
            One readable line per unmet transformation, naming each failed
            property; empty when every transformation meets them.
        """
        lines = []
        for name, algorithm, params in transformations:
            declared = algorithm.properties_for(params)
            reasons = []
            for prop, required in self.properties.items():
                if prop not in declared:
                    reasons.append(f"does not declare {prop!r}")
                elif declared[prop] != required:
                    reasons.append(f"{prop} is {declared[prop]!r}, required {required!r}")
            if reasons:
                lines.append(f"{name} ({algorithm.algorithm}): {', '.join(reasons)}")
        return lines
