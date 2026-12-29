"""The ``hold`` transformation class.

Wraps the hold math
(:func:`kcai_data_sampling_timeseries.transformations.hold.hold`)
into the unary transformation contract.
"""

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import HoldTransformationConfig
from kcai_data_sampling_timeseries.transformations.hold import hold


class Hold(TimeSeriesTransformation):
    """Repeat the last value of every channel during ``length`` steps from ``start``.

    Deterministic: the position and the length are parameters, nothing is
    drawn. Not reversible: the values under the fault are lost.
    """

    algorithm = "hold"

    #: The registered config schema this algorithm validates against.
    Config = HoldTransformationConfig

    #: Not window-consistent: the position counts from each window's first step.
    properties = {"window_consistent": False}

    @override
    def apply(
        self,
        xs: np.ndarray,  # (b, w, c) float
        rngs: list[np.random.Generator] | None = None,
    ) -> np.ndarray:
        """Freeze the stretch of the batch.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.

        Returns:
            The batch with the frozen stretch, same shape and dtype.
        """
        del rngs
        return hold(xs, start=self.params["start"], length=self.params["length"])
