"""The ``jitter`` transformation class.

Wraps the additive-noise math
(:func:`kcai_data_sampling_timeseries.transformations.jitter.jitter`, and
:func:`~kcai_data_sampling_timeseries.transformations.jitter.jitter_on_clock`
on the series clock) into the unary transformation contract.
"""

from typing import Any

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import JitterTransformationConfig
from kcai_data_sampling_timeseries.transformations.jitter import jitter, jitter_on_clock


class Jitter(TimeSeriesTransformation):
    """Add Gaussian noise of standard deviation ``sigma`` to each window.

    Stochastic: the noise is drawn, so a seed is required. With the default
    ``clock: window``, each window draws from its own generator, seeded by the
    seed, its parent id and the parameters, whatever the batch it lands in.
    With ``clock: series``, the noise of a step is drawn by position on the
    series clock, from the seed, the series, the channel and the parameters, so it needs
    each window's key: run it through ``transform`` (or call
    :meth:`apply_on_clock`), not ``apply`` on bare windows. Not reversible:
    the noise cannot be told apart from the signal.
    """

    algorithm = "jitter"

    #: The registered config schema this algorithm validates against.
    Config = JitterTransformationConfig

    #: With the default ``clock: window``, not window-consistent: the noise is drawn per window.
    #: With ``clock: series``, window-consistent (see :meth:`property_values`).
    properties = {"window_consistent": False}

    #: The noise is drawn: a seed is required and recorded.
    stochastic = True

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
        """Add the noise to the batch.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: One generator per window, provided by the base.

        Returns:
            The batch with the noise added, same shape and dtype.

        Raises:
            ValueError: With ``clock: series``: bare windows carry no position.
        """
        if self.params["clock"] == "series":
            raise ValueError("jitter: clock: series needs each window's key; use apply_on_clock or transform")
        assert rngs is not None
        return jitter(xs, sigma=self.params["sigma"], rngs=rngs)

    @override
    def apply_on_clock(self, xs: np.ndarray, keys: list[list[int]], origins: np.ndarray) -> np.ndarray:
        """Add the noise, drawn by position on the series clock.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            keys: Per window, one positional key per channel, from its series
                and the channel.
            origins: Position of each window's first step on the clock, ``(B,)``.

        Returns:
            The batch with the noise added, same shape and dtype.
        """
        return jitter_on_clock(xs, sigma=self.params["sigma"], keys=keys, origins=origins)
