"""What the user requires of the transformations, checked before anything runs.

The user states required property values (``requires.properties``) in the
``operations`` block; each transformation's declared properties
(:meth:`Transformation.declared_properties`) either meet them or not. Core
carries no vocabulary: a required property is valid when at least one
registered package schema (``Transformation.Properties``) declares it, and its
value must pass that schema's field type.

What happens to a transformation that does not meet the requirements is
``on_unmet``: ``ask`` the user (refused when nobody can answer), ``refuse``
outright, or ``continue`` without the guarantee. Acting on it is the job's
business; this module only validates the request and lists what fails it.
"""

from typing import Any, Literal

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
        on_unmet: What to do when a transformation does not meet them:
            ``ask`` (default; refused when there is no one to answer),
            ``refuse``, or ``continue`` without the guarantee.
    """

    model_config = ConfigDict(extra="forbid")

    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Required property name → value, checked against each transformation's declared properties.",
    )
    on_unmet: Literal["ask", "refuse", "continue"] = Field(
        default="ask",
        description="When a transformation does not meet them: ask (refused without a terminal), refuse, or continue.",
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

    def unmet(self, transformations: list[tuple[str, type[Transformation]]]) -> list[str]:
        """List the transformations that do not meet the required properties.

        A transformation whose package does not declare a required property
        cannot guarantee it, so it does not meet it.

        Args:
            transformations: ``(name, algorithm class)`` per configured
                transformation, in config order.

        Returns:
            One readable line per unmet transformation, naming each failed
            property; empty when every transformation meets them.
        """
        lines = []
        for name, algorithm in transformations:
            declared = algorithm.declared_properties()
            reasons = []
            for prop, required in self.properties.items():
                if prop not in declared:
                    reasons.append(f"does not declare {prop!r}")
                elif declared[prop] != required:
                    reasons.append(f"{prop} is {declared[prop]!r}, required {required!r}")
            if reasons:
                lines.append(f"{name} ({algorithm.algorithm}): {', '.join(reasons)}")
        return lines
