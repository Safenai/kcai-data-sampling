"""Lose the signal during a stretch of the window: the algorithm math.

``dropout(xs, start, length, value)`` is the pure numpy map; the
transformation class that wraps it into the unary contract lives in
``kcai_data_sampling_timeseries.api.transformations.dropout``.
"""

import numpy as np

from kcai_data_sampling_timeseries.transformations._checks import fault_steps, require_windows


def dropout(xs: np.ndarray, start: int, length: int | None = None, value: float = 0.0) -> np.ndarray:
    """Replace ``length`` steps from ``start`` by ``value``, on every channel.

    A loss of signal, as a source writes it: a constant in place of the
    measure. The steps stay, so the window keeps its shape. The dependence is
    **pointwise**: a step does not read any other step.

    Args:
        xs: Batch of windows shaped ``(B, W, C)``, floating point.
        start: First lost step; a negative value counts from the end of the
            window.
        length: Number of lost steps; ``None`` loses the signal up to the end
            of the window.
        value: Value written during the loss, in the units of the signal.

    Returns:
        The batch with the lost stretch, same shape and dtype.

    Raises:
        ValueError: If ``xs`` is not a floating-point ``(B, W, C)`` stack, or
            if the stretch leaves the window.
    """
    require_windows(xs, "dropout")
    out = xs.copy()
    out[:, fault_steps(xs.shape[1], start, length, "dropout")] = value
    return out
