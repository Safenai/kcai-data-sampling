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

from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from kcai_data_sampling_core.api.transformation import JOB_KEYS, Transformation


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
            property and, when changing one parameter would meet the
            requirements, which (see :meth:`fixes`); empty when every
            transformation meets them.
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
                line = f"{name} ({algorithm.algorithm}): {', '.join(reasons)}"
                fixes = self.fixes(algorithm, params)
                if fixes:
                    line += f"; to meet it, set {' or '.join(fixes)}"
                lines.append(line)
        return lines

    def met_by(self, properties: dict[str, Any]) -> bool:
        """Do these property values meet every required one?

        Args:
            properties: Property values, as :meth:`Transformation.properties_for`
                gives them.

        Returns:
            Whether each required property is declared with the required value.
        """
        return all(prop in properties and properties[prop] == required for prop, required in self.properties.items())

    def fixes(self, algorithm: type[Transformation], params: dict[str, Any]) -> list[str]:
        """The single parameter changes that would make a transformation meet the requirements.

        Only the parameters with a fixed set of choices (a ``Literal`` field of
        the algorithm's ``Config``) are tried, one at a time: they are the
        ones a property may depend on, since they cannot be swept. Each other
        choice is given to :meth:`Transformation.properties_for`, so the
        suggestion comes from the same code that decides the property.

        Args:
            algorithm: The algorithm class.
            params: The transformation's parameters (no job keys); a missing
                parameter takes its default.

        Returns:
            Each change as ``"name: value"``, in field order; empty when no
            single change meets the requirements.
        """
        config = algorithm.Config
        if config is None:
            return []
        fixes = []
        for field_name, field in config.model_fields.items():
            if field_name in JOB_KEYS or get_origin(field.annotation) is not Literal:
                continue
            current = params.get(field_name, field.default)
            for choice in get_args(field.annotation):
                if choice != current and self.met_by(algorithm.properties_for({**params, field_name: choice})):
                    fixes.append(f"{field_name}: {choice!r}")
        return fixes
