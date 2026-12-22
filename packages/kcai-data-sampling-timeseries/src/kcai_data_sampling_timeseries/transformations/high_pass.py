"""Remove the frequencies at or below a cutoff: the algorithm math.

``high_pass(xs, cutoff)`` is the pure numpy map; the transformation class that
wraps it into the unary contract lives in
``kcai_data_sampling_timeseries.api.transformations.high_pass``.
"""

import numpy as np

from kcai_data_sampling_timeseries.transformations._checks import require_windows


def high_pass(xs: np.ndarray, cutoff: float) -> np.ndarray:
    """Zero every frequency at or below ``cutoff``, per window and per channel.

    The filter is an ideal (brick-wall) one, computed with a real FFT along the
    time axis of each window: the components above ``cutoff`` are kept
    unchanged, the others are set to zero. It is the complement of
    :func:`~kcai_data_sampling_timeseries.transformations.low_pass.low_pass` at
    the same cutoff: the two outputs add up to the input. Frequency 0, the mean
    of the window, is always removed, so every output window is centred on 0.
    Its dependence is **global**: the output at one step depends on the whole
    window, so a window cut elsewhere gives a different result.

    Args:
        xs: Batch of windows shaped ``(B, W, C)``, floating point.
        cutoff: Highest frequency removed, in cycles per step, in ``(0, 0.5)``.

    Returns:
        The filtered batch, same shape and dtype.

    Raises:
        ValueError: If ``xs`` is not a floating-point ``(B, W, C)`` stack.
    """
    require_windows(xs, "high_pass")
    width = xs.shape[1]
    spectrum = np.fft.rfft(xs, axis=1)
    spectrum[:, np.fft.rfftfreq(width) <= cutoff, :] = 0
    return np.fft.irfft(spectrum, n=width, axis=1).astype(xs.dtype, copy=False)
