"""Repeat the last value during a stretch of the window: the algorithm math.

``hold(xs, start, length)`` is the pure numpy map; the transformation class
that wraps it into the unary contract lives in
``kcai_data_sampling_timeseries.api.transformations.hold``.
"""

import numpy as np

from kcai_data_sampling_timeseries.transformations._checks import fault_steps, require_windows


def hold(xs: np.ndarray, start: int, length: int | None = None) -> np.ndarray:
    """Repeat the value of the step before ``start`` over ``length`` steps, on every channel.

    A stuck sensor, or a source that sends its last value again: the signal
    freezes, then comes back. The dependence is **causal**: a frozen step reads
    one earlier step.

    Args:
        xs: Batch of windows shaped ``(B, W, C)``, floating point.
        start: First frozen step; a negative value counts from the end of the
            window. The step before it holds the repeated value, so the first
            step of the window cannot be frozen.
        length: Number of frozen steps; ``None`` freezes up to the end of the
            window.

    Returns:
        The batch with the frozen stretch, same shape and dtype.

    Raises:
        ValueError: If ``xs`` is not a floating-point ``(B, W, C)`` stack, if
            the stretch leaves the window, or if it starts at the first step.
    """
    require_windows(xs, "hold")
    frozen = fault_steps(xs.shape[1], start, length, "hold")
    if frozen.start == 0:
        raise ValueError("hold: the first step of the window has no earlier value to repeat")
    out = xs.copy()
    out[:, frozen] = xs[:, frozen.start - 1 : frozen.start]
    return out
