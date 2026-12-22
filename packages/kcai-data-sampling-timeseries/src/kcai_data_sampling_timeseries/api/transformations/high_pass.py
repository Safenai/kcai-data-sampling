"""The ``high_pass`` transformation class.

Wraps the FFT high-pass math
(:func:`kcai_data_sampling_timeseries.transformations.high_pass.high_pass`)
into the unary transformation contract.
"""

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import HighPassTransformationConfig
from kcai_data_sampling_timeseries.transformations.high_pass import high_pass


class HighPass(TimeSeriesTransformation):
    """Zero the frequencies at or below ``cutoff`` in each window (ideal FFT filter).

    Deterministic, and not reversible: the removed frequencies, the mean
    included, are gone.
    """

    algorithm = "high_pass"

    #: The registered config schema this algorithm validates against.
    Config = HighPassTransformationConfig

    #: Not window-consistent: the FFT spans the whole window, so the output at
    #: a step depends on where the window was cut.
    properties = {"window_consistent": False}

    @override
    def apply(
        self,
        xs: np.ndarray,  # (b, w, c) float
        rngs: list[np.random.Generator] | None = None,
    ) -> np.ndarray:
        """Filter the batch.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: Unused for this deterministic operation.

        Returns:
            The filtered batch, same shape and dtype.
        """
        del rngs
        return high_pass(xs, cutoff=self.params["cutoff"])
