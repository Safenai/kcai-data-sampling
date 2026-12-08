"""The ``drift`` transformation class.

Wraps the linear-drift math
(:func:`kcai_data_sampling_timeseries.transformations.drift.drift`) into the
unary transformation contract.
"""

from typing import Any

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import DriftTransformationConfig
from kcai_data_sampling_timeseries.transformations.drift import drift


class Drift(TimeSeriesTransformation):
    """Add a linear drift of ``slope`` per step to every channel of each window.

    Deterministic: the slope is a parameter, nothing is drawn. Not reversible:
    the added ramp cannot be told apart from a trend already present in the
    signal. With ``clock: series``, the ramp counts on the series clock, so it
    needs each window's position: run it through ``transform`` (or call
    :meth:`apply_at`), not ``apply`` on bare windows.
    """

    algorithm = "drift"

    #: The registered config schema this algorithm validates against.
    Config = DriftTransformationConfig

    #: With the default ``clock: window``, not window-consistent: the ramp starts at 0 at the window's first step.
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
        """Add the drift to bare windows, each on its own clock.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.

        Returns:
            The batch with the drift added, same shape and dtype.

        Raises:
            ValueError: With ``clock: series``: bare windows carry no position.
        """
        if self.params["clock"] == "series":
            raise ValueError("drift: clock: series needs each window's position; use apply_at or transform")
        return self.apply_at(xs, rngs, np.zeros(len(xs), dtype=np.int64))

    @override
    def apply_at(
        self,
        xs: np.ndarray,  # (b, w, c) float
        rngs: list[np.random.Generator] | None,
        origins: np.ndarray,
    ) -> np.ndarray:
        """Add the drift, the ramp counted from each window's position on the clock.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.
            origins: Position of each window's first step on the clock, ``(B,)``.

        Returns:
            The batch with the drift added, same shape and dtype.
        """
        del rngs
        return drift(xs, slope=self.params["slope"], origins=origins)
