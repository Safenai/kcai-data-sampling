"""The ``level_shift`` transformation class.

Wraps the level-shift math
(:func:`kcai_data_sampling_timeseries.transformations.level_shift.level_shift`)
into the unary transformation contract.
"""

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import LevelShiftTransformationConfig
from kcai_data_sampling_timeseries.transformations.level_shift import level_shift


class LevelShift(TimeSeriesTransformation):
    """Shift every step and every channel of each window by ``offset``.

    Deterministic: the offset is a parameter, nothing is drawn. Not
    reversible: the offset cannot be told apart from the signal's own level.
    """

    algorithm = "level_shift"

    #: The registered config schema this algorithm validates against.
    Config = LevelShiftTransformationConfig

    #: Window-consistent: the same offset is added at every step, so a window
    #: transformed alone equals the same window cut from the transformed series.
    properties = {"window_consistent": True, "domain": "time"}

    @override
    def apply(
        self,
        xs: np.ndarray,  # (b, w, c) float
        rngs: list[np.random.Generator] | None = None,
    ) -> np.ndarray:
        """Add the offset to the batch.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.

        Returns:
            The batch with the offset added, same shape and dtype.
        """
        del rngs
        return level_shift(xs, offset=self.params["offset"])
