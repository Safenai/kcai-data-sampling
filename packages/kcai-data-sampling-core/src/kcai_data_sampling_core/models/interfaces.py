"""The transformations interface configuration (NEW relative to dqm-ml).

There is exactly one pipeline stage — transform samples — so dqm-ml's three
interfaces collapse into one ``transformations`` interface.
"""

from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kcai_data_sampling_core.models.global_ import ErrorsConfig, StorageConfig
from kcai_data_sampling_core.models.outputs import SamplingOutputsConfig
from kcai_data_sampling_core.models.requirements import RequirementsConfig
from kcai_data_sampling_core.models.transformation import TransformationConfig


class SamplingInterfaceConfig(BaseModel):
    """Configuration of the single ``transformations`` interface.

    Attributes:
        storage: Storage override for this interface.
        errors: Error-handling override for this interface.
        transform_batch_size: Number of samples handed to ``apply`` at once,
            capped by the loader's ``load_batch_size``. The outputs of every
            transformation on those samples are held in memory together.
        outputs: Where the generated samples land (ledger + payload store).
        transformations: List of transformations, each applied independently
            to the same selection; order fixes only the output order. Each
            entry is validated against its algorithm's registered config
            schema.
        requires: The property values every transformation must declare, or
            ``None`` for no requirement. A transformation that does not meet
            them refuses the configuration at load.
    """

    model_config = ConfigDict(extra="forbid")

    storage: StorageConfig | None = None
    errors: ErrorsConfig | None = None
    transform_batch_size: int = Field(
        default=1,
        gt=0,
        description="Number of samples handed to a transformation at once, capped by load_batch_size.",
    )
    outputs: SamplingOutputsConfig = Field(description="Ledger + payload store configuration.")
    transformations: list[TransformationConfig] = Field(
        default_factory=list,
        description="Transformations, each applied independently to the same "
        "selection; order fixes only the output order. Each entry is "
        "validated against its algorithm's registered config schema.",
    )
    requires: RequirementsConfig | None = Field(
        default=None,
        description="Property values every transformation must declare; refused at load otherwise.",
    )

    @field_validator("transformations", mode="before")
    @classmethod
    def _resolve(cls, v: Any) -> Any:
        """Resolve each raw transformation entry against its registered schema.

        The YAML entries are plain dicts; this validator looks each ``type``
        up in the transformation registry, takes the algorithm's own config
        schema (``algorithm.Config``), and validates the entry against it, so
        required parameters and unknown fields are refused at config load.

        Args:
            v: The raw transformations list, or already-resolved instances.

        Returns:
            The list with every entry validated against its specific
            registered schema.

        Raises:
            ValueError: If a transformation type is unknown or an entry does
                not pass its algorithm's schema.
        """
        if not isinstance(v, list):
            return v
        from kcai_data_sampling_core.utils.registry import get_transformations_registry

        registry = get_transformations_registry()
        resolved: list[TransformationConfig] = []
        for entry in v:
            entry = dict(entry)
            algo = registry.get(entry.get("type", ""))
            if algo is None:
                raise ValueError(f"unknown transformation type {entry.get('type')!r}")
            config_cls = getattr(algo, "Config", TransformationConfig)
            resolved.append(config_cls.model_validate(entry))
        return resolved

    @model_validator(mode="after")
    def _requirements_met(self) -> Self:
        """Refuse the configuration when a transformation does not meet ``requires``.

        Checked per configured entry, before any sweep expansion, with the
        entry's own parameters: a property may depend on a parameter that
        cannot be swept (see :meth:`Transformation.property_values`).

        Returns:
            The configuration, unchanged.

        Raises:
            ValueError: If at least one transformation does not meet the
                required properties; the message names each one and why.
        """
        if self.requires is None:
            return self
        from kcai_data_sampling_core.api.transformation import JOB_KEYS
        from kcai_data_sampling_core.utils.registry import get_transformations_registry

        registry = get_transformations_registry()
        unmet = self.requires.unmet(
            [
                (
                    entry.name or entry.type,
                    registry[entry.type],
                    {k: v for k, v in entry.model_dump().items() if k not in JOB_KEYS},
                )
                for entry in self.transformations
            ]
        )
        if unmet:
            raise ValueError(
                "transformations that do not meet operations.requires:\n" + "\n".join(f"  - {line}" for line in unmet)
            )
        return self
