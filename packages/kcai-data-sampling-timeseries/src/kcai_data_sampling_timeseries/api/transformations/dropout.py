"""The ``dropout`` transformation class.

Wraps the dropout math
(:func:`kcai_data_sampling_timeseries.transformations.dropout.dropout`)
into the unary transformation contract.
"""

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import DropoutTransformationConfig
from kcai_data_sampling_timeseries.transformations.dropout import dropout


class Dropout(TimeSeriesTransformation):
    """Replace every channel by ``value`` during ``length`` steps from ``start``.

    Deterministic: the position and the length are parameters, nothing is
    drawn. Not reversible: the values under the fault are lost.
    """

    algorithm = "dropout"

    #: The registered config schema this algorithm validates against.
    Config = DropoutTransformationConfig

    #: Not window-consistent: the position counts from each window's first step.
    properties = {"window_consistent": False}

    @override
    def apply(
        self,
        xs: np.ndarray,  # (b, w, c) float
        rngs: list[np.random.Generator] | None = None,
    ) -> np.ndarray:
        """Lose the signal on the stretch of the batch.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.

        Returns:
            The batch with the lost stretch, same shape and dtype.
        """
        del rngs
        return dropout(xs, start=self.params["start"], length=self.params["length"], value=self.params["value"])
