"""The ``add_sinusoid`` transformation class.

Wraps the added-sinusoid math
(:func:`kcai_data_sampling_timeseries.transformations.add_sinusoid.add_sinusoid`)
into the unary transformation contract.
"""

from typing import Any

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import AddSinusoidTransformationConfig
from kcai_data_sampling_timeseries.transformations.add_sinusoid import add_sinusoid


class AddSinusoid(TimeSeriesTransformation):
    """Add a sinusoid of a given frequency to every channel of each window.

    Deterministic: the frequency, amplitude and phase are parameters, nothing
    is drawn. Not reversible: the added component cannot be told apart from
    the same frequency already present in the signal. With ``clock: series``,
    the phase counts on the series clock, so it needs each window's position:
    run it through ``transform`` (or call :meth:`apply_at`), not ``apply`` on
    bare windows.
    """

    algorithm = "add_sinusoid"

    #: The registered config schema this algorithm validates against.
    Config = AddSinusoidTransformationConfig

    #: With the default ``clock: window``, not window-consistent: the phase counts from the window's first step.
    #: With ``clock: series``, window-consistent (see :meth:`property_values`).
    properties = {"window_consistent": False, "domain": "time"}

    @classmethod
    @override
    def property_values(cls, params: dict[str, Any]) -> dict[str, Any]:
        """Window-consistent only on the series clock.

        Args:
            params: The transformation's parameters.

        Returns:
            The properties: ``window_consistent`` when ``clock`` is ``series``.
        """
        return {**cls.properties, "window_consistent": params.get("clock") == "series"}

    @override
    def apply(
        self,
        xs: np.ndarray,  # (b, w, c) float
        rngs: list[np.random.Generator] | None = None,
    ) -> np.ndarray:
        """Add the sinusoid to bare windows, each on its own clock.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.

        Returns:
            The batch with the sinusoid added, same shape and dtype.

        Raises:
            ValueError: With ``clock: series``: bare windows carry no position.
        """
        if self.params["clock"] == "series":
            raise ValueError("add_sinusoid: clock: series needs each window's position; use apply_at or transform")
        return self.apply_at(xs, rngs, np.zeros(len(xs), dtype=np.int64))

    @override
    def apply_at(
        self,
        xs: np.ndarray,  # (b, w, c) float
        rngs: list[np.random.Generator] | None,
        origins: np.ndarray,
    ) -> np.ndarray:
        """Add the sinusoid, its phase counted from each window's position on the clock.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.
            origins: Position of each window's first step on the clock, ``(B,)``.

        Returns:
            The batch with the sinusoid added, same shape and dtype.
        """
        del rngs
        return add_sinusoid(
            xs,
            frequency=self.params["frequency"],
            amplitude=self.params["amplitude"],
            phase=self.params["phase"],
            origins=origins,
        )
