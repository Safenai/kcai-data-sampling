"""Base transformation class.

    T : x ↦ x'

A transformation is one fully specified operation: algorithm + resolved
parameters + seed + model. The family describes what the map does — declared
by the algorithm, defaulting to the role of the model in producing the output
when it is not declared; everything else is declared by the algorithm.
"""

import hashlib
import json
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from kcai_data_sampling_core.api.output import Output
from kcai_data_sampling_core.api.roles import check_model
from kcai_data_sampling_core.api.selection import Batch

#: The keys of a transformation's config entry that belong to the job, not to
#: the algorithm: they never reach the resolved parameters.
JOB_KEYS = ("name", "type", "seed", "storage", "columns")

#: Default family = role of the model in producing the output. Used only when
#: an algorithm does not declare ``family`` itself (role says where the model
#: plugs in; family says what the map does).
FAMILY_BY_ROLE: dict[str | None, str] = {
    None: "procedural",
    "tool": "generative",
    "target": "adversarial",
}


class Transformation:
    """Shared identity and declarations for every transformation.

    Lifecycle methods live in the arity subclasses, :class:`UnaryTransformation`
    and, later, :class:`NAryTransformation`. Construction resolves the
    parameters **through the algorithm's registered pydantic ``Config``** — the
    single declaration of parameters and defaults, so a bad config fails fast
    at load — and enforces that exactly the slot named by ``model_role`` is
    filled.

    Attributes:
        algorithm: Set by every algorithm; the registry-resolved ``type``.
        family: The map's kind, ``None`` to derive it from the role of the
            model: ``"procedural"`` (no model), ``"generative"`` (tool) or
            ``"adversarial"`` (target).
        Config: The registered pydantic schema the algorithm's params are
            validated against; declared by every algorithm package.
        model_role: The model's role, ``None | "tool" | "target"``, which fixes
            the slot to fill.
        model_methods: The methods the model must expose (see ``api.roles``),
            checked at construction.
        stochastic: Does the algorithm draw randomness? Only then does a seed
            draw.
        arity: ``"unary"`` (``"n-ary"`` later), fixed by the base class.
        clips: May the output leave the selection's value range? A declaration:
            the base clips to the range only when this is set; an undeclared
            overflow is refused.
        reversible: Is ``x`` determined by ``x'``? A structural declaration,
            frozen on the row for the downstream judge.
        Properties: The pydantic schema of the properties the algorithm must
            declare, set by a datatype package; ``None`` when none is
            required.
        properties: The declared property values, validated against
            ``Properties`` by :meth:`declared_properties`; they hold for the
            default parameters, and :meth:`property_values` can make them
            depend on the parameters.
        seed: The random seed; always accepted by the config, but only drawn
            when ``stochastic`` (relaxed seed rule).
        params: The fully resolved parameters, complete.
        tool_model: The tool model instance, or ``None``.
        target_model: The target model instance, or ``None``.
    """

    #: Set by every algorithm.
    algorithm: str = "?"

    #: The map's kind, or ``None`` to derive it from the model's role.
    family: str | None = None

    #: The registered pydantic schema of this algorithm's parameters;
    #: validated at construction (``model_validate`` → dump). An algorithm
    #: without one declares no parameters.
    Config: Any = None

    #: The model, if any: its role, None | "tool" | "target", which fixes the
    #: slot to fill; and the methods that model must expose (see ``api.roles``),
    #: checked at construction.
    model_role: str | None = None
    model_methods: tuple[str, ...] = ()

    #: Does the algorithm draw randomness? Only then does a seed exist.
    stochastic: bool = False

    #: "unary" | "n-ary", fixed by the base class.
    arity: str = "unary"

    #: Can the output leave the sample's range of values, so that it has to be
    #: clipped back to it? A declaration: the base clips, to the range the
    #: selection declares, only when it is set. An undeclared overflow is
    #: refused. The range itself has one source, the selection.
    clips: bool = False

    #: Is `x` determined by `x'`? A structural declaration about the map (a
    #: flip is a bijection, a crop discards), on trust: resolved parameters can
    #: break it where the range clips. Frozen on the row for the downstream
    #: judge; the interface itself draws nothing from it.
    reversible: bool = False

    #: The schema of the properties the algorithm must declare. Core defines
    #: none: a datatype package sets one (typically on the base class its
    #: algorithms share), and its fields are the package's vocabulary. ``None``
    #: means no property is required, and none may be declared.
    Properties: type[BaseModel] | None = None

    #: The declared property values, keyed by the ``Properties`` field names.
    properties: dict[str, Any] = {}

    @classmethod
    def declared_properties(cls) -> dict[str, Any]:
        """Validate the class-level ``properties`` against the ``Properties`` schema.

        A class-level check: it needs no configuration, so it can run when the
        algorithm is discovered, before any run. The class-level values are
        the ones that hold for the default parameters; see
        :meth:`properties_for` for a configured transformation.

        Returns:
            The validated properties, as the schema dumps them; empty when the
            algorithm has no ``Properties`` schema.

        Raises:
            ValueError: If properties are declared without a schema, if a
                declared property is not in the schema, or if the values fail
                it (a required property missing, a value of the wrong type).
        """
        return cls._validated_properties(cls.properties)

    @classmethod
    def property_values(cls, params: dict[str, Any]) -> dict[str, Any]:
        """Return the property values for these parameters, before validation.

        The hook a package overrides when a property depends on a parameter
        (a property that holds only in one mode, for example). The default is
        the class-level ``properties``, whatever the parameters. An override
        reads only parameters that cannot be swept: it may be given the
        configured entry before its sweeps are expanded.

        Args:
            params: The transformation's parameters (no job keys).

        Returns:
            The property values, validated by :meth:`properties_for`.
        """
        del params
        return dict(cls.properties)

    @classmethod
    def properties_for(cls, params: dict[str, Any]) -> dict[str, Any]:
        """Validate the property values of a configured transformation.

        Args:
            params: The transformation's parameters (no job keys).

        Returns:
            :meth:`property_values` for these parameters, validated against
            the ``Properties`` schema; empty when there is no schema.

        Raises:
            ValueError: If the values fail the schema (see
                :meth:`declared_properties`).
        """
        return cls._validated_properties(cls.property_values(params))

    @classmethod
    def _validated_properties(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Validate property values against the ``Properties`` schema.

        Args:
            values: The property values to validate.

        Returns:
            The validated values, as the schema dumps them; empty when there
            is no schema and no value.

        Raises:
            ValueError: If values are given without a schema, if one is not
                in the schema, or if they fail it.
        """
        if cls.Properties is None:
            if values:
                raise ValueError(
                    f"{cls.algorithm}: declares properties {sorted(values)} but has no "
                    "`Properties` schema to validate them"
                )
            return {}
        unknown = sorted(set(values) - set(cls.Properties.model_fields))
        if unknown:
            raise ValueError(
                f"{cls.algorithm}: unknown properties {unknown}; {cls.Properties.__name__} declares "
                f"{sorted(cls.Properties.model_fields)}"
            )
        try:
            validated = cls.Properties.model_validate(values)
        except ValidationError as exc:
            raise ValueError(f"{cls.algorithm}: invalid properties for {cls.Properties.__name__}: {exc}") from exc
        return validated.model_dump()

    def __init__(self, config: dict[str, Any] | None = None):
        """Build the transformation from a resolved configuration.

        Args:
            config: ``seed`` (accepted for any algorithm, drawn only when
                stochastic), ``tool_model``, ``target_model``, and any resolved
                algorithm parameter.

        Raises:
            ValueError: If a parameter fails the registered ``Config`` schema
                (unknown or missing), if the slot named by ``model_role``
                is not filled exactly, or if a ``stochastic`` algorithm is
                given no seed.
        """
        config = dict(config or {})
        seed = config.pop("seed", None)
        self.tool_model: Any = config.pop("tool_model", None)
        self.target_model: Any = config.pop("target_model", None)
        self.params: dict[str, Any] = self.resolve(config)

        # Seed rule: a seed is accepted for any algorithm, but a
        # deterministic one has no draw, so it is stored as None; a stochastic
        # one requires a seed outright (only then does a draw exist).
        if self.stochastic and seed is None:
            raise ValueError(
                f"{self.algorithm}: a stochastic algorithm requires a seed; set "
                "'seed' in the transformation config (deterministic algorithms record None)"
            )
        self.seed: int | None = int(seed) if self.stochastic else None

        # Exactly the slot named by the role must be filled.
        needs = {"tool": self.tool_model, "target": self.target_model}
        for role, model in needs.items():
            if (model is not None) != (self.model_role == role):
                raise ValueError(
                    f"{self.algorithm}: model_role={self.model_role!r} but {role}_model="
                    f"{getattr(model, 'name', model)!r}; exactly the slot named by "
                    f"model_role must be filled"
                )
        if self.model_role is not None:
            check_model(self.algorithm, self.model_role, needs[self.model_role], self.model_methods)

    def _family(self) -> str:
        """The effective family: the declared one, or the role-derived default.

        Returns:
            ``self.family`` when the algorithm declares one, else
            ``FAMILY_BY_ROLE[model_role]``.
        """
        return self.family or FAMILY_BY_ROLE[self.model_role]

    def transform(self, batch: Batch, value_range: tuple[float, float] | None = None) -> list[Output]:
        """Transform one batch into one ``Output`` per row.

        Args:
            batch: The decoded sample batch.
            value_range: The selection's ``(low, high)``, or ``None`` to skip
                the range handling.

        Returns:
            One ``Output`` per transformed row, in batch order.

        Raises:
            NotImplementedError: Subclasses implement the stage.
        """
        raise NotImplementedError

    def select_parents(self, batch: Batch) -> Batch:
        """Pair rows for an n-ary stage.

        Args:
            batch: The decoded sample batch.

        Returns:
            The paired batch an n-ary algorithm operates on.

        Raises:
            NotImplementedError: N-ary subclasses implement pairing; a unary
                stage never calls it.
        """
        raise NotImplementedError

    def fit_to_range(self, out: np.ndarray, value_range: tuple[float, float] | None) -> np.ndarray:
        """Clip if the algorithm declared it; then check.

        Args:
            out: The algorithm's output batch.
            value_range: ``(low, high)`` domain of the selection, or ``None``
                to leave the output unchecked.

        Returns:
            The output, clipped when the algorithm declares ``clips``.

        Raises:
            ValueError: If the output leaves the range and the algorithm did
                not declare ``clips``.
        """
        if value_range is None:
            return out
        low, high = value_range
        if self.clips:
            clipped: np.ndarray = np.clip(out, low, high)
            if np.issubdtype(out.dtype, np.integer) and clipped.dtype != out.dtype:
                clipped = clipped.astype(out.dtype)
            return clipped
        lo, hi = float(out.min()), float(out.max())
        if lo < low or hi > high:
            raise ValueError(
                f"{self.algorithm} left the selection's value range [{low}, {high}]: output in "
                f"[{lo:.4g}, {hi:.4g}]. An algorithm whose output can leave it declares `clips = True`."
            )
        return out

    def resolve(self, given: dict[str, Any]) -> dict[str, Any]:
        """Complete the parameters, validating them through the registered ``Config``.

        The algorithm's registered pydantic schema (``self.Config``) is the
        only declaration of parameters and defaults: required parameters,
        ranges and unknown fields are refused here, defaults are filled by the
        schema, and the resolved parameters come out of ``model_dump`` — there
        is no second hand-maintained parameter table.

        Args:
            given: The raw parameters from the config.

        Returns:
            The parameters, complete, with every declared default filled in.

        Raises:
            ValueError: If an unknown parameter is given or a required one is
                missing (validated against ``self.Config``).
        """
        config_type = getattr(type(self), "Config", None)
        if config_type is None:
            return dict(given)
        # The config schema also carries the job-entry keys (name, type, seed,
        # storage, columns); only the algorithm's own parameters reach the row.
        validated = config_type.model_validate(given)
        return {k: v for k, v in validated.model_dump().items() if k not in JOB_KEYS}

    def rngs(self, keys: list[str]) -> list[np.random.Generator] | None:
        """Yield one generator per output, seeded by seed, params and parent id(s).

        Seeding from the output's parent ids makes a draw independent of both
        the batch and the order of the run. The resolved ``params`` are hashed
        in too, so the swept variants of one parent (one instance per value,
        same seed) each draw their own randomness.

        Args:
            keys: One key per output (the parent id, or the joined parent ids
                for n-ary), used to derive each generator's seed.

        Returns:
            One ``np.random.Generator`` per key, or ``None`` when the algorithm
            is deterministic.
        """
        if not self.stochastic:
            return None
        assert self.seed is not None
        params_key = json.dumps(self.params, sort_keys=True, default=str)
        return [
            np.random.default_rng(
                [
                    self.seed,
                    int.from_bytes(hashlib.sha1(f"{k}::{params_key}".encode()).digest()[:8], "big"),
                ]
            )
            for k in keys
        ]

    def describe(self) -> dict[str, Any]:
        """Return the declaration-level fields every output row carries.

        Returns:
            A dictionary with ``algorithm``, ``family``, ``arity``,
            ``reversible``, ``properties`` (for these parameters, see
            :meth:`properties_for`), ``params``, ``seed``, ``tool_model``
            and ``target_model`` (models lowered to their ``name``).
        """
        return {
            "algorithm": self.algorithm,
            "family": self._family(),
            "arity": self.arity,
            "reversible": self.reversible,
            "properties": self.properties_for(self.params),
            "params": dict(self.params),
            "seed": self.seed,
            "tool_model": getattr(self.tool_model, "name", None),
            "target_model": getattr(self.target_model, "name", None),
        }
