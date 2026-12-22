"""Add a linear drift: the algorithm math.

``drift(xs, slope, origins)`` is the pure numpy map; the transformation class that wraps
it into the unary contract lives in
``kcai_data_sampling_timeseries.api.transformations.drift``.
"""

import numpy as np

from kcai_data_sampling_timeseries.transformations._checks import clock_steps, require_windows


def drift(xs: np.ndarray, slope: float, origins: np.ndarray | None = None) -> np.ndarray:
    """Add ``slope * t`` to every channel.

    ``t`` is the step on a clock: each window's first step is at
    ``origins[i]``. Without ``origins``, every window starts at 0, so the drift
    is 0 on the window's first step and ``slope * (W - 1)`` on its last, and
    two overlapping windows get different offsets on the steps they share.
    With the windows' positions on a series clock, they get the same offset on
    every step they share. The dependence is **pointwise**: the added value at a
    step depends on that step's position only.

    Args:
        xs: Batch of windows shaped ``(B, W, C)``, floating point.
        slope: Change added per step, in the units of the signal; negative
            values drift down.
        origins: Position of each window's first step on the clock, shape
            ``(B,)``, or ``None`` for 0 (each window on its own clock).

    Returns:
        The batch with the drift added, same shape and dtype.

    Raises:
        ValueError: If ``xs`` is not a floating-point ``(B, W, C)`` stack.
    """
    require_windows(xs, "drift")
    steps = clock_steps(xs, origins)
    return (xs + (steps * slope)[:, :, None]).astype(xs.dtype, copy=False)
