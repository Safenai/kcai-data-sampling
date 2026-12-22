"""Add Gaussian noise to every step: the algorithm math.

``jitter(xs, sigma, rngs)`` is the pure numpy map, with each window's own
generator; ``jitter_on_clock(xs, sigma, keys, origins)`` draws the same noise by
position on the series clock instead. The transformation class that wraps them
into the unary contract lives in
``kcai_data_sampling_timeseries.api.transformations.jitter``.
"""

import numpy as np

from kcai_data_sampling_timeseries.transformations._checks import require_windows
from kcai_data_sampling_timeseries.transformations._positional import positional_normals


def jitter(xs: np.ndarray, sigma: float, rngs: list[np.random.Generator]) -> np.ndarray:
    """Add independent ``N(0, sigma²)`` noise to every step and channel.

    Each window draws its noise from its own generator, so its output never
    depends on the other windows of the batch. The dependence is **pointwise**:
    the noise at a step is drawn for that step alone.

    Args:
        xs: Batch of windows shaped ``(B, W, C)``, floating point.
        sigma: Standard deviation of the noise, in the units of the signal,
            ``>= 0``.
        rngs: One generator per window, in batch order.

    Returns:
        The batch with the noise added, same shape and dtype.

    Raises:
        ValueError: If ``xs`` is not a floating-point ``(B, W, C)`` stack, or
            if there is not exactly one generator per window.
    """
    require_windows(xs, "jitter")
    if len(rngs) != len(xs):
        raise ValueError(f"jitter: expected one generator per window, got {len(rngs)} for {len(xs)}")
    noise = np.stack([rng.normal(0.0, sigma, size=xs.shape[1:]) for rng in rngs]) if len(xs) else 0.0
    return (xs + noise).astype(xs.dtype, copy=False)


def jitter_on_clock(xs: np.ndarray, sigma: float, keys: list[list[int]], origins: np.ndarray) -> np.ndarray:
    """Add ``N(0, sigma²)`` noise drawn by position on the series clock.

    The noise of a channel at absolute step ``t`` depends only on that
    channel's key (its series and channel) and on ``t``: two windows of one series get the same noise on the
    steps they share, so the result is window-consistent.

    Args:
        xs: Batch of windows shaped ``(B, W, C)``, floating point.
        sigma: Standard deviation of the noise, in the units of the signal,
            ``>= 0``.
        keys: Per window, one positional key per channel (see
            :func:`~kcai_data_sampling_timeseries.transformations._positional.positional_uniforms`).
        origins: Each window's first step on the clock, shape ``(B,)``.

    Returns:
        The batch with the noise added, same shape and dtype.

    Raises:
        ValueError: If ``xs`` is not a floating-point ``(B, W, C)`` stack, or
            if there is not exactly one key per window and channel.
    """
    require_windows(xs, "jitter")
    if len(keys) != len(xs):
        raise ValueError(f"jitter: expected one key per window, got {len(keys)} for {len(xs)}")
    _, w, c = xs.shape
    noise = sigma * positional_normals(keys, origins, w, c)
    return (xs + noise).astype(xs.dtype, copy=False)
