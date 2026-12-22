"""Add a sinusoid of a given frequency: the algorithm math.

``add_sinusoid(xs, frequency, amplitude, phase)`` is the pure numpy map; the
transformation class that wraps it into the unary contract lives in
``kcai_data_sampling_timeseries.api.transformations.add_sinusoid``.
"""

import numpy as np

from kcai_data_sampling_timeseries.transformations._checks import clock_steps, require_windows


def add_sinusoid(
    xs: np.ndarray,
    frequency: float,
    amplitude: float,
    phase: float = 0.0,
    origins: np.ndarray | None = None,
) -> np.ndarray:
    """Add ``amplitude * sin(2π * frequency * t + phase)`` to every channel.

    ``t`` is the step on a clock: each window's first step is at
    ``origins[i]``. Without ``origins``, every window starts at 0, so the phase
    is relative to the window's first step and two overlapping windows get the
    sinusoid at different phases on the steps they share. With the windows'
    positions on a series clock, they get the same value on every step they
    share. The dependence is **pointwise**: the added value at a step depends on
    that step's position only.

    Args:
        xs: Batch of windows shaped ``(B, W, C)``, floating point.
        frequency: Frequency of the sinusoid, in cycles per step, in
            ``(0, 0.5]``.
        amplitude: Peak amplitude, in the units of the signal, ``>= 0``.
        phase: Phase at step 0 of the clock, in radians: the window's first
            step without ``origins``.
        origins: Position of each window's first step on the clock, shape
            ``(B,)``, or ``None`` for 0 (each window on its own clock).

    Returns:
        The batch with the sinusoid added, same shape and dtype.

    Raises:
        ValueError: If ``xs`` is not a floating-point ``(B, W, C)`` stack.
    """
    require_windows(xs, "add_sinusoid")
    steps = clock_steps(xs, origins)
    wave = amplitude * np.sin(2 * np.pi * frequency * steps + phase)
    return (xs + wave[:, :, None]).astype(xs.dtype, copy=False)
