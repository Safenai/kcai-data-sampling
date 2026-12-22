"""The ``impulse_noise`` transformation class.

Wraps the impulse-noise math
(:func:`kcai_data_sampling_timeseries.transformations.impulse_noise.impulse_noise`,
and :func:`~kcai_data_sampling_timeseries.transformations.impulse_noise.impulse_noise_on_clock`
on the series clock) into the unary transformation contract.
"""

from typing import Any

import numpy as np
from typing_extensions import override

from kcai_data_sampling_timeseries.api.transformation import TimeSeriesTransformation
from kcai_data_sampling_timeseries.configs import ImpulseNoiseTransformationConfig
from kcai_data_sampling_timeseries.transformations.impulse_noise import impulse_noise, impulse_noise_on_clock


class ImpulseNoise(TimeSeriesTransformation):
    """Apply isolated spikes of size ``amplitude``, each step hit with probability ``rate``.

    Stochastic: the noise is drawn, so a seed is required. With the default
    ``clock: window``, each window draws from its own generator, seeded by the
    seed, its parent id and the parameters, whatever the batch it lands in.
    With ``clock: series``, the spikes of a step are drawn by position on the
    series clock, from the seed, the series, the channel and the parameters, so it needs
    each window's key: run it through ``transform`` (or call
    :meth:`apply_on_clock`), not ``apply`` on bare windows. Not reversible:
    the noise cannot be told apart from the signal.
    """

    algorithm = "impulse_noise"

    #: The registered config schema this algorithm validates against.
    Config = ImpulseNoiseTransformationConfig

    #: With the default ``clock: window``, not window-consistent: the spikes are drawn per window.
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
        """Apply the noise to the batch.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            rngs: One generator per window, provided by the base.

        Returns:
            The noisy batch, same shape and dtype.

        Raises:
            ValueError: With ``clock: series``: bare windows carry no position.
        """
        p = self.params
        if p["clock"] == "series":
            raise ValueError("impulse_noise: clock: series needs each window's key; use apply_on_clock or transform")
        assert rngs is not None
        return impulse_noise(xs, rate=p["rate"], amplitude=p["amplitude"], rngs=rngs, mode=p["mode"])

    @override
    def apply_on_clock(self, xs: np.ndarray, keys: list[list[int]], origins: np.ndarray) -> np.ndarray:
        """Apply the spikes, drawn by position on the series clock.

        Args:
            xs: Batch of windows shaped ``(B, W, C)``, floating point.
            keys: Per window, one positional key per channel, from its series
                and the channel.
            origins: Position of each window's first step on the clock, ``(B,)``.

        Returns:
            The noisy batch, same shape and dtype.
        """
        p = self.params
        return impulse_noise_on_clock(
            xs, rate=p["rate"], amplitude=p["amplitude"], keys=keys, origins=origins, mode=p["mode"]
        )
